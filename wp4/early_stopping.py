"""Validation-only early stopping with an owned CPU copy of the best state."""
import math


class ValidationEarlyStopper:
    def __init__(self, patience=3, min_delta=0.0):
        if type(patience) is not int or patience < 1:
            raise ValueError("patience must be a positive integer")
        if isinstance(min_delta, bool) or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative")
        self.patience, self.min_delta = patience, min_delta
        self.best_loss, self.best_epoch, self.best_state = math.inf, None, None
        self.bad_epochs, self.epochs_run, self.stopped = 0, 0, False

    def observe(self, validation_loss, model, epoch):
        if not math.isfinite(validation_loss):
            raise ValueError("validation loss must be finite")
        if type(epoch) is not int or epoch != self.epochs_run + 1 or self.stopped:
            raise ValueError("early stopping epochs must advance consecutively")
        self.epochs_run = epoch
        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch = float(validation_loss), epoch
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        self.stopped = self.bad_epochs >= self.patience
        return self.stopped

    def restore(self, model):
        if self.best_state is None:
            raise ValueError("no validated model state exists")
        model.load_state_dict(self.best_state)

    def report(self):
        return {"criterion": "validation_loss", "mode": "min", "patience": self.patience,
                "min_delta": self.min_delta, "epochs_run": self.epochs_run,
                "best_epoch": self.best_epoch, "best_validation_loss": self.best_loss,
                "stop_reason": "patience" if self.stopped else "max_epochs",
                "restored_best_state": self.best_state is not None}
