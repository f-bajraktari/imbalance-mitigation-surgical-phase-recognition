import logging
import torch
from torch import optim
from torch.utils.data import DataLoader
import pytorch_lightning as pl
# from pytorch_lightning.core.lightning import LightningModule # veraltet
from pytorch_lightning import LightningModule
from torch import nn
from pycm import ConfusionMatrix
import numpy as np
import pickle
from torchmetrics import Accuracy, FBetaScore, Precision, Recall
import torch.nn.functional as F

# focalloss_new
#class FocalLoss(nn.Module):
#   def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
#        super(FocalLoss, self).__init__()
#        self.gamma = gamma
#        self.alpha = alpha
#        self.reduction = reduction
#
#    def forward(self, inputs, targets):
#        # inputs: [N, C], targets: [N]
#        # ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
#        weight = self.alpha.to(inputs.device) if self.alpha is not None else None  # focalloss_new
#        eps = 1e-6
#        ce_loss = F.cross_entropy(inputs, targets, weight=weight, reduction='none')  # focalloss_changed
#        pt = torch.exp(-ce_loss).clamp(min=eps, max=1.0)
#        focal_weight = (1 - pt).clamp(min=eps, max=1.0).pow(self.gamma#)
#        loss = focal_weight * ce_loss
#        if self.reduction == 'mean':
#            return loss.mean()
#        elif self.reduction == 'sum':
#            return loss.sum()
#        return loss

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha  # Tensor der Form [C] oder None
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 1. Ungewichtete Log-Wahrscheinlichkeiten
        log_probs = F.log_softmax(inputs, dim=1)              # [N, C]
        # 2. log_pt: für jedes Sample i: log Wahrscheinlichkeit der korrekten Klasse y_i
        log_pt = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)  # [N]
        # 3. p_t berechnen
        pt = log_pt.exp().clamp(min=1e-6, max=1.0)             # [N]
        # 4. Focal-Gewicht ohne α: (1 - p_t)^γ
        focal_weight = (1.0 - pt).pow(self.gamma)              # [N]

        # ───────────────────────────────────────────────────────────────────────
        # Hier muss man self.alpha erst auf das selbe device schieben, 
        # bevor man modulo targets indiziert:
        if self.alpha is not None:
            # 1) self.alpha auf inputs.device verschieben
            alpha_device = self.alpha.to(inputs.device)       # [C], jetzt auf CPU oder GPU wie inputs
            # 2) dann pro Sample das richtige Gewicht auslesen
            alpha_t = alpha_device[targets]                   # [N]
        else:
            alpha_t = torch.ones_like(pt)                      # [N], falls kein α übergeben wurde
        # ───────────────────────────────────────────────────────────────────────

        # 6. Ungewichteter CE-Loss: -log(p_t)
        ce_unweighted = -log_pt                               # [N]
        # 7. Finaler Focal-Loss: α_t * (1 - p_t)^γ * (-log p_t)
        loss = alpha_t * focal_weight * ce_unweighted         # [N]

        # 8. Aggregation
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss



class FeatureExtraction(LightningModule):
    def __init__(self, hparams, model, dataset):
        super(FeatureExtraction, self).__init__()
        self.save_hyperparameters(hparams)
        # self.hparams = hparams  veraltet
        self.batch_size = hparams.batch_size
        self.dataset = dataset
        self.num_tasks = self.hparams.num_tasks  # output stem 0, output phase 1 , output phase and tool 2
        self.log_vars = nn.Parameter(torch.zeros(2))
        self.bce_loss = nn.BCEWithLogitsLoss()
        # self.ce_loss = nn.CrossEntropyLoss(weight=torch.from_numpy(self.dataset.class_weights).float())
        self.ce_loss = FocalLoss(alpha=torch.from_numpy(self.dataset.class_weights).float(), gamma=self.hparams.focal_gamma)  # focalloss_new
        self.sig_f = nn.Sigmoid()
        self.current_video_idx = self.dataset.df["test"].video_idx.min()
        self.init_metrics()

        # store model
        self.current_stems = []
        self.current_phase_labels = []
        self.current_p_phases = []
        self.len_test_data = len(self.dataset.data["test"])
        self.model = model
        self.best_metrics_high = {"val_acc_phase": 0}
        self.test_acc_per_video = {}
        self.pickle_path = None

        self.test_outputs = []

    def init_metrics(self):
        # self.train_acc_phase = pl.metrics.Accuracy()  # veraltet
        self.train_acc_phase = Accuracy(task="multiclass", num_classes=7)
        # self.val_acc_phase = pl.metrics.Accuracy()  # veraltet
        self.val_acc_phase = Accuracy(task="multiclass", num_classes=7)
        # self.test_acc_phase = pl.metrics.Accuracy()  # veraltet
        self.test_acc_phase = Accuracy(task="multiclass", num_classes=7)
        self.test_precision_phase = Precision(task="multiclass", average="none", num_classes=7)  # new prec rec
        self.test_recall_phase = Recall(task="multiclass", average="none", num_classes=7)  # new prec rec
        if self.num_tasks == 2:
            # self.train_acc_tool = pl.metrics.Accuracy()  # veraltet
            self.train_acc_tool = Accuracy(task="multilabel", num_labels=7)
            # self.val_acc_tool = pl.metrics.Accuracy()  # veraltet
            self.val_acc_tool = Accuracy(task="multilabel", num_labels=7)
            # self.val_f1_tool = pl.metrics.FBeta(num_classes=7, multilabel=True)  # veraltet
            self.val_f1_tool = FBetaScore(task="multilabel", num_labels=7)
            # self.train_f1_tool = pl.metrics.FBeta(num_classes=7, multilabel=True)  # veraltet
            self.train_f1_tool = FBetaScore(task="multilabel", num_labels=7)

    def set_export_pickle_path(self):
        self.pickle_path = self.hparams.output_path / "cholec80_pickle_export"
        self.pickle_path.mkdir(exist_ok=True)
        print(f"setting export_pickle_path: {self.pickle_path}")

    # ---------------------
    # TRAINING
    # ---------------------

    def forward(self,x):
        stem, phase, tool = self.model.forward(x)
        return stem, phase, tool

    def loss_phase_tool(self, p_phase, p_tool, labels_phase, labels_tool, num_tasks):
        loss_phase = self.ce_loss(p_phase, labels_phase)
        if num_tasks == 1:
            return loss_phase
        # else
        labels_tool = torch.stack(labels_tool, dim=1).detach().float()
        loss_tools = self.bce_loss(p_tool, labels_tool.float())
        # automatic balancing
        precision1 = torch.exp(-self.log_vars[0])
        loss_phase_l = precision1 * loss_phase + self.log_vars[0]
        precision2 = torch.exp(-self.log_vars[1])
        loss_tool_l = precision2 * loss_tools + self.log_vars[1]
        loss = loss_phase_l + loss_tool_l
        return loss



    def training_step(self, batch, batch_idx):
        x, y_phase, y_tool = batch
        _, p_phase, p_tool = self.forward(x)
        loss = self.loss_phase_tool(p_phase, p_tool, y_phase, y_tool, self.num_tasks)
        # acc_phase, acc_tool, loss
        if self.num_tasks == 2:
            self.train_acc_tool(p_tool, torch.stack(y_tool, dim=1))
            self.log("train_acc_tool", self.train_acc_tool, on_epoch=True, on_step=False, sync_dist=True)
            self.train_f1_tool(p_tool, torch.stack(y_tool, dim=1))
            self.log("train_f1_tool", self.train_f1_tool, on_epoch=True, on_step=False, sync_dist=True)
        self.train_acc_phase(p_phase, y_phase)
        self.log("train_acc_phase", self.train_acc_phase, on_epoch=True, on_step=True, sync_dist=True)
        self.log("loss", loss, prog_bar=True, logger=True, on_epoch=True, on_step=True, sync_dist=True)
        return loss



    def validation_step(self, batch, batch_idx):
        x, y_phase, y_tool = batch
        _, p_phase, p_tool = self.forward(x)
        loss = self.loss_phase_tool(p_phase, p_tool, y_phase, y_tool, self.num_tasks)
        # acc_phase, acc_tool, loss
        if self.num_tasks == 2:
            self.val_acc_tool(p_tool, torch.stack(y_tool, dim=1))
            self.log("val_acc_tool", self.val_acc_tool, on_epoch=True, on_step=False, sync_dist=True)
            self.val_f1_tool(p_tool, torch.stack(y_tool, dim=1))
            self.log("val_f1_tool", self.val_f1_tool, on_epoch=True, on_step=False, sync_dist=True)
        self.val_acc_phase(p_phase, y_phase)
        self.log("val_acc_phase", self.val_acc_phase, on_epoch=True, on_step=False)
        self.log("val_loss", loss, prog_bar=True, logger=True, on_epoch=True, on_step=False, sync_dist=True)

    def get_phase_acc(self, true_label, pred):
        pred = torch.FloatTensor(pred)
        pred_phase = torch.softmax(pred, dim=1)
        labels_pred = torch.argmax(pred_phase, dim=1).cpu().numpy()
        cm = ConfusionMatrix(
            actual_vector=true_label,
            predict_vector=labels_pred,
        )
        return cm.Overall_ACC, cm.PPV, cm.TPR, cm.classes, cm.F1_Macro

    def save_to_drive(self, vid_index):
        acc, ppv, tpr, keys, f1 = self.get_phase_acc(self.current_phase_labels,
                                                     self.current_p_phases)
        save_path = self.pickle_path / f"{self.hparams.fps_sampling_test}fps"
        save_path.mkdir(exist_ok=True)
        save_path_txt = save_path / f"video_{vid_index:02d}_{self.hparams.fps_sampling_test}fps_acc.txt"
        save_path_vid = save_path / f"video_{vid_index:02d}_{self.hparams.fps_sampling_test}fps.pkl"

        with open(save_path_txt, "w") as f:
            f.write(
                f"vid: {vid_index}; acc: {acc}; ppv: {ppv}; tpr: {tpr}; keys: {keys}; f1: {f1}"
            )
            self.test_acc_per_video[vid_index] = acc
            print(
                f"save video {vid_index} | acc: {acc:.4f} | f1: {f1}"
            )
        with open(save_path_vid, 'wb') as f:
            pickle.dump([
                np.asarray(self.current_stems),
                np.asarray(self.current_p_phases),
                np.asarray(self.current_phase_labels)
            ], f)

    def test_step(self, batch, batch_idx):

        x, y_phase, (vid_idx, img_name, img_index, tool_Grasper, tool_Bipolar,
               tool_Hook, tool_Scissors, tool_Clipper, tool_Irrigator,
               tool_SpecimenBag) = batch
        vid_idx_raw = vid_idx.cpu().numpy()
        with torch.no_grad():
            stem, y_hat, _ = self.forward(x)
        #self.test_acc_phase(y_hat, y_phase)
        mask = np.isin(vid_idx_raw, self.dataset.eval_vids)  # new prec rec
        if mask.any():  # new prec rec
            preds = y_hat.argmax(dim=1)[mask]  # new prec rec
            labels = y_phase[mask]  # new prec rec
            self.test_acc_phase.update(preds, labels)  # new prec rec
            self.test_precision_phase.update(preds, labels)  # new prec rec
            self.test_recall_phase.update(preds, labels)  # new prec rec
        
        #self.log("test_acc_phase", self.test_acc_phase, on_epoch=True, on_step=True)
        vid_idxs, indexes = np.unique(vid_idx_raw, return_index=True)
        vid_idxs = [int(x) for x in vid_idxs]
        index_next = len(vid_idx) if len(vid_idxs) == 1 else indexes[1]
        for i in range(len(vid_idxs)):
            vid_idx = vid_idxs[i]
            index = indexes[i]
            if vid_idx != self.current_video_idx:
                self.save_to_drive(self.current_video_idx)
                self.current_stems = []
                self.current_phase_labels = []
                self.current_p_phases = []
                if len(vid_idxs) <= i + 1:
                    index_next = len(vid_idx_raw)
                else:
                    index_next = indexes[i+1]  # for the unlikely case that we have 3 phases in one batch
                self.current_video_idx = vid_idx
            y_hat_numpy = np.asarray(y_hat.cpu()).squeeze()
            self.current_p_phases.extend(
                np.asarray(y_hat_numpy[index:index_next, :]).tolist())
            self.current_stems.extend(
                stem[index:index_next, :].cpu().detach().numpy().tolist())
            y_phase_numpy = y_phase.cpu().numpy()
            self.current_phase_labels.extend(
                np.asarray(y_phase_numpy[index:index_next]).tolist())

        if (batch_idx + 1) * self.hparams.batch_size >= self.len_test_data:
            self.save_to_drive(vid_idx)
            print(f"Finished extracting all videos...")
        self.test_outputs.append({"vid_idx": vid_idx_raw, "y_hat": y_hat.cpu().numpy(), "y_phase": y_phase.cpu().numpy()})



    '''
    def test_epoch_end(self, outputs):
        self.log("test_acc_train", np.mean(np.asarray([self.test_acc_per_video[x]for x in
                                                       self.dataset.vids_for_training])))
        self.log("test_acc_val", np.mean(np.asarray([self.test_acc_per_video[x]for x in
                                                     self.dataset.vids_for_val])))
        self.log("test_acc_test", np.mean(np.asarray([self.test_acc_per_video[x] for x in
                                                      self.dataset.vids_for_test])))
        self.log("test_acc", float(self.test_acc_phase.compute()))
    '''    
    def on_test_epoch_end(self):  # <-- Changed from test_epoch_end to on_test_epoch_end
        self.log("test_acc_train", np.mean([self.test_acc_per_video[x] for x in
                                        self.dataset.vids_for_training]))
        self.log("test_acc_val", np.mean([self.test_acc_per_video[x] for x in
                                      self.dataset.vids_for_val]))
        self.log("test_acc_test", np.mean([self.test_acc_per_video[x] for x in
                                       self.dataset.vids_for_test]))
        self.log("test_acc", float(self.test_acc_phase.compute()))
    
        # clear stored outputs after epoch ends (good practice)
        self.test_outputs.clear()  # <-- New line
                
        # new prec rec: log precision and recall per phase
        per_phase_p = self.test_precision_phase.compute()  # new prec rec
        per_phase_r = self.test_recall_phase.compute()  # new prec rec
        for i, phase in enumerate(self.dataset.class_labels):  # new prec rec
            self.log(f"test_precision_{phase}", per_phase_p[i], on_epoch=True)  # new prec rec
            self.log(f"test_recall_{phase}", per_phase_r[i], on_epoch=True)  # new prec rec

        # new prec rec: reset precision and recall metrics
        self.test_precision_phase.reset()  # new prec rec
        self.test_recall_phase.reset()  # new prec rec
        self.test_acc_phase.reset()

    # ---------------------
    # TRAINING SETUP
    # ---------------------
    def configure_optimizers(self):
        """
        return whatever optimizers we want here
        :return: list of optimizers
        """
        optimizer = optim.Adam(self.parameters(),
                               lr=self.hparams.learning_rate)
        #scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        return [optimizer]  #, [scheduler]

    def __dataloader(self, split=None):
        dataset = self.dataset.data[split]
        if self.hparams.batch_size > self.hparams.model_specific_batch_size_max:
            print(
                f"The choosen batchsize is too large for this model."
                f" It got automatically reduced from: {self.hparams.batch_size} to {self.hparams.model_specific_batch_size_max}"
            )
            self.hparams.batch_size = self.hparams.model_specific_batch_size_max

        if split == "val" or split == "test":
            should_shuffle = False
        else:
            should_shuffle = True
        print(f"split: {split} - shuffle: {should_shuffle}")
        worker = self.hparams.num_workers
        if split == "test":
            print(
                "worker set to 0 due to test"
            )  # otherwise for extraction the order in which data is loaded is not sorted e.g. 1,2,3,4, --> 1,5,3,2
            worker = 0

        loader = DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,
            shuffle=should_shuffle,
            num_workers=worker,
            pin_memory=True,
        )
        return loader

    def train_dataloader(self):
        """
        Intialize train dataloader
        :return: train loader
        """
        dataloader = self.__dataloader(split="train")
        logging.info("training data loader called - size: {}".format(
            len(dataloader.dataset)))
        return dataloader

    def val_dataloader(self):
        """
        Initialize val loader
        :return: validation loader
        """
        dataloader = self.__dataloader(split="val")
        logging.info("validation data loader called - size: {}".format(
            len(dataloader.dataset)))
        return dataloader


    def test_dataloader(self):
        dataloader = self.__dataloader(split="test")
        logging.info("test data loader called  - size: {}".format(
            len(dataloader.dataset)))
        print(f"starting video idx for testing: {self.current_video_idx}")
        self.set_export_pickle_path()
        return dataloader

    @staticmethod
    def add_module_specific_args(parser):  # pragma: no cover
        cholec_fe_module = parser.add_argument_group(
            title='cholec_fe_module specific args options')
        cholec_fe_module.add_argument("--learning_rate",
                                      default=0.001,
                                      type=float)
        cholec_fe_module.add_argument("--num_tasks",
                                      default=1,
                                      type=int,
                                      choices=[1, 2])
        cholec_fe_module.add_argument("--optimizer_name",
                                      default="adam",
                                      type=str)
        cholec_fe_module.add_argument("--batch_size", default=32, type=int)
        cholec_fe_module.add_argument("--focal_gamma", default=2.0, type=float, help="Gamma-Parameter für Focal Loss")  # focalloss_new
        return parser
