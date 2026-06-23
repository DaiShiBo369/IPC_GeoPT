import json
import os

import numpy as np
import torch

from exp.exp_basic import Exp_Basic


class Exp_IPC(Exp_Basic):
    def __init__(self, args):
        super(Exp_IPC, self).__init__(args)
        self._visual = None
        self._visual_import_failed = False
        self._train_baseline_losses = None
        self.target_mean = None
        self.target_std = None
        if bool(args.normalize):
            stats = self.dataset.get_cloth_target_stats()
            self.target_mean = torch.as_tensor(stats["mean"], device=self.device, dtype=torch.float32).view(1, 1, -1)
            self.target_std = torch.as_tensor(stats["std"], device=self.device, dtype=torch.float32).view(1, 1, -1)
            print(
                "IPC target normalization enabled. "
                f"mean={stats['mean'].tolist()} std={stats['std'].tolist()} count={stats['count']}"
            )

    def _move_batch(self, batch):
        if len(batch) == 4:
            pos, fx, cond, y = batch
            point_indices = None
        elif len(batch) == 5:
            pos, fx, cond, y, point_indices = batch
        else:
            raise RuntimeError(f"IPC batch must have 4 or 5 tensors, got {len(batch)}")
        return (
            pos.to(self.device, non_blocking=True),
            fx.to(self.device, non_blocking=True),
            cond.to(self.device, non_blocking=True),
            y.to(self.device, non_blocking=True),
            None if point_indices is None else point_indices.to(self.device, non_blocking=True),
        )

    def _forward(self, pos, fx):
        return self.model(pos, fx)

    def _decode_output(self, out: torch.Tensor) -> torch.Tensor:
        if self.target_mean is None or self.target_std is None:
            return out
        return out * self.target_std + self.target_mean

    def _encode_target(self, y: torch.Tensor) -> torch.Tensor:
        if self.target_mean is None or self.target_std is None:
            return y
        return (y - self.target_mean) / self.target_std

    def _cloth_mask(self, fx: torch.Tensor) -> torch.Tensor:
        if fx.ndim != 3 or fx.size(-1) <= 9:
            raise RuntimeError(f"IPC fx must have shape [B, N, >=10], got {tuple(fx.shape)}")
        return fx[..., 9] > 0.5

    def _require_cloth_points(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim != 2:
            raise RuntimeError(f"IPC cloth mask must have shape [B, N], got {tuple(mask.shape)}")

        cloth_counts = mask.sum(dim=1)
        if (cloth_counts == 0).any().item():
            missing = (cloth_counts == 0).nonzero(as_tuple=False).flatten().detach().cpu().tolist()
            raise RuntimeError(f"IPC batch samples have no cloth points at batch indices: {missing}")
        return cloth_counts

    def _cloth_masked_mse(self, out: torch.Tensor, y: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        if out.shape != y.shape:
            raise RuntimeError(f"IPC prediction/target shape mismatch: out={tuple(out.shape)}, y={tuple(y.shape)}")

        mask = self._cloth_mask(fx)
        if out.shape[:2] != mask.shape:
            raise RuntimeError(f"IPC output/mask shape mismatch: out={tuple(out.shape)}, mask={tuple(mask.shape)}")
        return self._cloth_masked_mse_with_mask(out, y, mask)

    def _cloth_masked_mse_with_mask(
        self,
        out: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        cloth_counts = self._require_cloth_points(mask).to(dtype=out.dtype)
        cloth_weight = mask.unsqueeze(-1).to(dtype=out.dtype)
        squared_error = (out - y).pow(2).mul(cloth_weight).sum(dim=(1, 2))
        return torch.mean(squared_error / (cloth_counts * out.size(-1)))

    def _training_loss(self, out: torch.Tensor, y: torch.Tensor, fx: torch.Tensor) -> torch.Tensor:
        return self._cloth_masked_mse(out, self._encode_target(y), fx)

    def _average_loss_on_loader(self, loader) -> float:
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch in loader:
                pos, fx, _, y, _ = self._move_batch(batch)
                out = self._forward(pos, fx)
                batch_loss = self._training_loss(out, y, fx)
                total_loss += batch_loss.item() * pos.size(0)
        total = max(len(loader.dataset), 1)
        return total_loss / total

    def _get_train_baseline_losses(self):
        if self._train_baseline_losses is not None:
            return self._train_baseline_losses

        physical_zero_loss = 0.0
        decoded_mean_loss = 0.0
        with torch.no_grad():
            for batch in self.train_loader:
                _, fx, _, y, _ = self._move_batch(batch)
                batch_size = y.size(0)

                physical_zero_out = self._encode_target(torch.zeros_like(y))
                decoded_mean_out = torch.zeros_like(y)
                physical_zero_loss += self._training_loss(physical_zero_out, y, fx).item() * batch_size
                decoded_mean_loss += self._training_loss(decoded_mean_out, y, fx).item() * batch_size

        total = max(len(self.train_loader.dataset), 1)
        self._train_baseline_losses = {
            "physical_zero": physical_zero_loss / total,
            "decoded_mean": decoded_mean_loss / total,
        }
        return self._train_baseline_losses

    def vali(self):
        return self._average_loss_on_loader(self.test_loader)

    def load_pretrained_with_filter(self, model, pretrained_path, exclude_layers=None, map_location="cpu"):
        if exclude_layers is None:
            exclude_layers = ("mlp2", "ln_3")

        pretrained = torch.load(pretrained_path, map_location=map_location)
        if isinstance(pretrained, dict) and "state_dict" in pretrained:
            pretrained = pretrained["state_dict"]
        model_state = model.state_dict()

        filtered = {
            key: value
            for key, value in pretrained.items()
            if key in model_state
            and model_state[key].shape == value.shape
            and not any(excluded in key for excluded in exclude_layers)
        }
        skipped = len(pretrained) - len(filtered)
        model_state.update(filtered)
        model.load_state_dict(model_state)

        print(f"[Pretrain] Loaded {len(filtered)}/{len(pretrained)} parameters; skipped {skipped}.")
        return model

    def _build_optimizer(self):
        if self.args.optimizer == "AdamW":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
            )
        if self.args.optimizer == "Adam":
            return torch.optim.Adam(
                self.model.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
            )
        raise ValueError("Optimizer only AdamW or Adam")

    def _build_scheduler(self, optimizer):
        if self.args.scheduler == "OneCycleLR":
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.args.lr,
                epochs=self.args.epochs,
                steps_per_epoch=len(self.train_loader),
                pct_start=self.args.pct_start,
            )
        if self.args.scheduler == "CosineAnnealingLR":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epochs)
        if self.args.scheduler == "StepLR":
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=self.args.step_size,
                gamma=self.args.gamma,
            )
        raise ValueError("Scheduler must be OneCycleLR, CosineAnnealingLR, or StepLR")

    def train(self):
        if self.args.finetune:
            pretrained_path = os.path.join("./checkpoints", self.args.finetune_name + ".pt")
            self.model = self.load_pretrained_with_filter(self.model, pretrained_path)

        optimizer = self._build_optimizer()
        scheduler = self._build_scheduler(optimizer)
        baseline_losses = self._get_train_baseline_losses()
        train_loss_list = []
        val_loss_list = []

        for ep in range(self.args.epochs):
            self.model.train()
            train_loss = 0.0

            for batch in self.train_loader:
                pos, fx, _, y, _ = self._move_batch(batch)
                out = self._forward(pos, fx)
                loss = self._training_loss(out, y, fx)

                train_loss += loss.item() * out.size(0)
                optimizer.zero_grad()
                loss.backward()

                if self.args.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                optimizer.step()

                if self.args.scheduler == "OneCycleLR":
                    scheduler.step()

            if self.args.scheduler in ("CosineAnnealingLR", "StepLR"):
                scheduler.step()

            total_train = max(len(self.train_loader.dataset), 1)
            train_loss /= total_train
            print("Epoch {} Train loss: {:.5f}".format(ep, train_loss))
            train_loss_list.append(train_loss)

            val_loss = self.vali()
            print("Epoch {} Val loss: {:.5f}".format(ep, val_loss))
            val_loss_list.append(val_loss)

            if ep % 100 == 0:
                self._save_model()
            if ep % 10 == 0:
                self._save_logs(train_loss_list, val_loss_list, baseline_losses)

        self._save_model(final=True)
        self._save_logs(train_loss_list, val_loss_list, baseline_losses, final=True)

    def _save_model(self, final=False):
        os.makedirs("./checkpoints", exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join("./checkpoints", self.args.save_name + ".pt"))

    def _cleanup_legacy_logs(self, log_dir):
        legacy_names = (
            "_test_loss.npy",
            "_train_norm_mse.npy",
            "_train_relerr.npy",
            "_val_relerr.npy",
            "_train_accel_relerr.npy",
            "_train_velocity_relerr.npy",
            "_val_accel_relerr.npy",
            "_val_velocity_relerr.npy",
        )
        for suffix in legacy_names:
            legacy_path = os.path.join(log_dir, self.args.save_name + suffix)
            if os.path.exists(legacy_path):
                os.remove(legacy_path)

    def _save_logs(self, train_loss_list, val_loss_list, baseline_losses, final=False):
        os.makedirs("./training_logs", exist_ok=True)
        self._cleanup_legacy_logs("./training_logs")
        train_loss_array = np.asarray(train_loss_list, dtype=np.float32)
        val_loss_array = np.asarray(val_loss_list, dtype=np.float32)
        physical_zero_array = np.full(
            train_loss_array.shape,
            baseline_losses["physical_zero"],
            dtype=np.float32,
        )
        decoded_mean_array = np.full(
            train_loss_array.shape,
            baseline_losses["decoded_mean"],
            dtype=np.float32,
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_train_loss.npy"),
            train_loss_array,
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_val_loss.npy"),
            val_loss_array,
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_baseline_physical_zero_loss.npy"),
            physical_zero_array,
        )
        np.save(
            os.path.join("./training_logs", self.args.save_name + "_baseline_decoded_mean_loss.npy"),
            decoded_mean_array,
        )

    def test(self):
        self._load_checkpoint()
        use_full_mesh = bool(self.args.test_full_mesh)
        loader = self.test_loader_full if use_full_mesh else self.test_loader
        mode = "full_mesh" if use_full_mesh else "sampled"
        label = "test full mesh" if use_full_mesh else "test sampled"
        self._evaluate_loader(loader, label, mode)

    def _load_checkpoint(self):
        checkpoint_path = os.path.join("./checkpoints", self.args.save_name + ".pt")
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))

    def _evaluate_loader(self, loader, label, mode):
        self.model.eval()
        result_dir = os.path.join("./results", self.args.save_name)
        os.makedirs(result_dir, exist_ok=True)
        output_dir = os.path.join(result_dir, "test_outputs")
        os.makedirs(output_dir, exist_ok=True)
        frame_ids = getattr(loader.dataset, "frame_ids", None)
        if frame_ids is None:
            raise RuntimeError("IPC test output saving requires loader.dataset.frame_ids.")
        sample_offset = 0

        total_loss = 0.0

        with torch.no_grad():
            for batch_id, batch in enumerate(loader, start=1):
                pos, fx, _, y, point_indices = self._move_batch(batch)
                raw_out = self._forward(pos, fx)
                batch_loss = self._training_loss(raw_out, y, fx)
                total_loss += batch_loss.item() * pos.size(0)
                out = self._decode_output(raw_out)

                mask = self._cloth_mask(fx)
                pred_velocity = fx[..., 3:6] + out
                true_velocity = fx[..., 3:6] + y
                self._save_test_outputs(
                    output_dir,
                    frame_ids,
                    sample_offset,
                    pos,
                    fx,
                    y,
                    out,
                    pred_velocity,
                    true_velocity,
                    mask,
                    point_indices,
                )
                sample_offset += out.size(0)

                self._maybe_visualize(pos, y, out, batch_id)

        total = max(len(loader.dataset), 1)
        loss = total_loss / total
        print(f"{label} loss:{loss}")

        self._save_test_metrics(result_dir, loss, mode)

    def _save_test_outputs(
        self,
        output_dir,
        frame_ids,
        sample_offset,
        pos,
        fx,
        y,
        out,
        pred_velocity,
        true_velocity,
        mask,
        point_indices,
    ):
        batch_size = pos.size(0)
        if sample_offset + batch_size > len(frame_ids):
            raise RuntimeError(
                "IPC test frame_ids shorter than evaluated batch order: "
                f"offset={sample_offset}, batch={batch_size}, frame_ids={len(frame_ids)}"
            )
        if point_indices is None:
            raise RuntimeError("IPC test output saving requires point indices from the data loader.")
        if point_indices.shape != mask.shape:
            raise RuntimeError(
                "IPC point index shape must match cloth mask shape: "
                f"point_indices={tuple(point_indices.shape)}, mask={tuple(mask.shape)}"
            )

        pos_np = pos.detach().cpu().numpy()
        velocity_np = fx[..., 3:6].detach().cpu().numpy()
        pred_accel_np = out.detach().cpu().numpy()
        true_accel_np = y.detach().cpu().numpy()
        pred_velocity_np = pred_velocity.detach().cpu().numpy()
        true_velocity_np = true_velocity.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()
        point_indices_np = point_indices.detach().cpu().numpy()

        for batch_index in range(batch_size):
            frame_id = int(frame_ids[sample_offset + batch_index])
            cloth_mask = mask_np[batch_index]
            frame_point_indices = point_indices_np[batch_index, cloth_mask].astype(np.int64, copy=False)
            np.savez_compressed(
                os.path.join(output_dir, f"frame_{frame_id}.npz"),
                frame_id=np.array(frame_id, dtype=np.int64),
                pos=pos_np[batch_index, cloth_mask],
                input_velocity=velocity_np[batch_index, cloth_mask],
                pred_accel=pred_accel_np[batch_index, cloth_mask],
                true_accel=true_accel_np[batch_index, cloth_mask],
                pred_velocity=pred_velocity_np[batch_index, cloth_mask],
                true_velocity=true_velocity_np[batch_index, cloth_mask],
                point_indices=frame_point_indices,
            )

    def _save_test_metrics(
        self,
        result_dir,
        loss,
        mode,
    ):
        metrics = {
            "loss": float(loss),
            "mode": mode,
        }
        with open(os.path.join(result_dir, "test_metrics.json"), "w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)

    def _maybe_visualize(self, pos, y, out, batch_id):
        if self.args.vis_num <= 0 or batch_id >= self.args.vis_num:
            return
        if self._visual_import_failed:
            return
        if self._visual is None:
            try:
                from utils.visual import visual
            except ImportError as exc:
                print(f"Skipping visualization because utils.visual could not be imported: {exc}")
                self._visual_import_failed = True
                return
            self._visual = visual
        print("visual: ", batch_id)
        self._visual(pos, y, out, self.args, batch_id)
