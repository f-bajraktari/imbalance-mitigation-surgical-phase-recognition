import logging
import torch
from torch import optim
# from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
# from pytorch_lightning.metrics.utils import _input_format_classification
#from pytorch_lightning.core.lightning import LightningModule
from pytorch_lightning import LightningModule
from utils.metric_helper import AccuracyStages, RecallOverClasse, PrecisionOverClasses
from torch import nn
import numpy as np
import wandb
import torch.nn.functional as F  


#class FocalLoss(nn.Module):
#    def __init__(self, alpha=None, gamma=1.97, reduction='mean'):
#        super(FocalLoss, self).__init__()
#        self.alpha = alpha
#        self.gamma = gamma
#        self.reduction = reduction
#
#    def forward(self, inputs, targets):
#        # Gewicht auf das richtige Device verschieben
#        weight = self.alpha.to(inputs.device) if self.alpha is not None else None  # focalloss_new
#        ce_loss = F.cross_entropy(inputs, targets, weight=weight, reduction='none')  # focalloss_changed
#        pt = torch.exp(-ce_loss)
#        loss = ((1 - pt) ** self.gamma) * ce_loss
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

## MC Dropout: start
def enable_dropout(model: nn.Module):
    """Setzt nur die Dropout-Layer in den Trainingsmodus."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()                               # Änderung: Dropout aktivieren

def mc_predict(model, x, n_samples=20):
    """Führt n_samples stochastische Forward-Passes mit Dropout durch."""
    model.eval()
    enable_dropout(model)                          # Änderung: Dropout einschalten
    all_probs = []
    for _ in range(n_samples):
        probs = model(x)                           # TeCNO.forward liefert Softmax-Probs
        all_probs.append(probs)
    all_probs   = torch.stack(all_probs)           
    mean_probs  = all_probs.mean(0)                
    std_probs = all_probs.std(dim=0)
    return mean_probs, std_probs                    # Änderung: Rückgabe von Mittelwert & standardabweichung
## MC Dropout: end

class TeCNO(LightningModule):
    def __init__(self, hparams, model, dataset):
        # super(TeCNO, self).__init__()
        super().__init__() 
        # self.hparams = hparams
        self.save_hyperparameters(hparams)
        self.batch_size = hparams.batch_size
        self.dataset = dataset
        self.model = model
        self.weights_train = np.asarray(self.dataset.weights["train"])
        # self.ce_loss = nn.CrossEntropyLoss(weight=torch.from_numpy(self.weights_train).float())
        self.ce_loss = FocalLoss(            alpha=torch.from_numpy(self.weights_train).float(), gamma=self.hparams.focal_gamma)  # focalloss_new
        self.init_metrics()
        self._val_outputs = []
        self._train_outputs = []
        self._test_outputs = []
        

    def init_metrics(self):
        self.train_acc_stages = AccuracyStages(num_stages=self.hparams.mstcn_stages)
        self.val_acc_stages = AccuracyStages(num_stages=self.hparams.mstcn_stages)
        self.max_acc_last_stage = {"epoch": 0, "acc": 0}
        self.max_acc_global = {"epoch": 0, "acc": 0 , "stage": 0, "last_stage_max_acc_is_global": False}

        #self.precision_metric = PrecisionOverClasses(num_classes=7)
        self.precision_metric = PrecisionOverClasses(num_classes=self.hparams.out_features)
        #self.recall_metric = RecallOverClasse(num_classes=7)
        self.recall_metric = RecallOverClasse(num_classes=self.hparams.out_features)
        #self.cm_metric = ConfusionMatrix(num_classes=10)

    def forward(self, x):
        video_fe = x.transpose(2, 1)
        y_classes = self.model(video_fe)
        y_classes = torch.softmax(y_classes, dim=2)
        return y_classes

    def loss_function(self, y_classes, labels):
        stages = y_classes.shape[0]
        clc_loss = 0
        for j in range(stages):  ### make the interuption free stronge the more layers.
            p_classes = y_classes[j].squeeze().transpose(1, 0)
            ce_loss = self.ce_loss(p_classes, labels.squeeze())
            clc_loss += ce_loss
        clc_loss = clc_loss / (stages * 1.0)
        return clc_loss

    def get_class_acc(self, y_true, y_classes):
        y_true = y_true.squeeze()
        y_classes = y_classes.squeeze()
        y_classes = torch.argmax(y_classes, dim=0)
        acc_classes = torch.sum(
            y_true == y_classes).float() / (y_true.shape[0] * 1.0)
        return acc_classes

    def get_class_acc_each_layer(self, y_true, y_classes):
        y_true = y_true.squeeze()
        accs_classes = []
        for i in range(y_classes.shape[0]):
            acc_classes = self.get_class_acc(y_true, y_classes[i, 0])
            accs_classes.append(acc_classes)
        return accs_classes


    '''def log_precision_and_recall(self, precision, recall, step):
        for n,p in enumerate(precision):
            if not p.isnan():
                self.log(f"{step}_precision_{self.dataset.class_labels[n]}",p ,on_step=True, on_epoch=True)
        for n,p in enumerate(recall):
            if not p.isnan():
                self.log(f"{step}_recall_{self.dataset.class_labels[n]}",p ,on_step=True, on_epoch=True)'''

    def calc_precision_and_recall(self, y_pred, y_true, step="val"):
        last_logits = y_pred[-1]
        if last_logits.ndim == 3:
            last_logits = last_logits.squeeze().transpose(1, 0)
        preds = torch.argmax(last_logits, dim=1)
        targets = y_true.squeeze()
        # y_max_pred, y_true = _input_format_classification(y_pred[-1], y_true, threshold=0.5)
        precision = self.precision_metric(preds, targets)
        recall = self.recall_metric(preds, targets)
        #if step == "val":
        #    self.log_precision_and_recall(precision, recall, step=step)
        return precision, recall

    def log_average_precision_recall(self, outputs, step="val"):
        precision_list = [o["precision"] for o in outputs]
        recall_list = [o["recall"] for o in outputs]
        x = torch.stack(precision_list)
        y = torch.stack(recall_list)
        phase_avg_precision = [torch.mean(x[~x[:, n].isnan(), n]) for n in range(x.shape[1])]
        phase_avg_recall = [torch.mean(y[~y[:, n].isnan(), n]) for n in range(x.shape[1])]
        phase_avg_precision = torch.stack(phase_avg_precision)
        phase_avg_recall = torch.stack(phase_avg_recall)
        phase_avg_precision_over_video = phase_avg_precision[~phase_avg_precision.isnan()].mean()
        phase_avg_recall_over_video = phase_avg_recall[~phase_avg_recall.isnan()].mean()
        self.log(f"{step}_avg_precision", phase_avg_precision_over_video, on_epoch=True, on_step=False)
        self.log(f"{step}_avg_recall", phase_avg_recall_over_video, on_epoch=True, on_step=False)
        
        # Phasenweise Precision und Recall zusätzlich loggen # new prec rec
        for idx, p in enumerate(phase_avg_precision):                          # new prec rec
            self.log(f"{step}_precision_phase{idx}", p, on_epoch=True, on_step=False)  # new prec rec
        for idx, r in enumerate(phase_avg_recall):                             # new prec rec
            self.log(f"{step}_recall_phase{idx}",    r, on_epoch=True, on_step=False)  # new prec rec



    def training_step(self, batch, batch_idx):
        stem, y_hat, y_true = batch
        y_pred = self.forward(stem)
        loss = self.loss_function(y_pred, y_true)
        self.log("loss", loss, on_epoch=True, on_step=True, prog_bar=True)
        precision, recall = self.calc_precision_and_recall(y_pred, y_true, step="train")
        acc_stages=self.train_acc_stages(y_pred, y_true)
        acc_stages_dict = {f"train_S{s+1}_acc":acc_stages[s] for s in range(len(acc_stages))}
        acc_stages_dict["train_acc"] = acc_stages_dict.pop(f"train_S{len(acc_stages)}_acc") # Renaming metric of last Stage
        self.log_dict(acc_stages_dict, on_epoch=True, on_step=False)
        #return {"loss":loss, "precision": precision, "recall": recall}
        self._train_outputs.append({"precision": precision, "recall": recall})  # neu: Ausgabe speichern :contentReference[oaicite:4]{index=4}
        return {"loss": loss}


    # def training_epoch_end(self, outputs):
    #     self.log_average_precision_recall(outputs, step="train")
    def on_train_epoch_end(self):
        if not self._train_outputs:
            return
        self.log_average_precision_recall(self._train_outputs, step="train")
        self._train_outputs.clear()


    def validation_step(self, batch, batch_idx):
        stem, y_hat, y_true = batch
        y_pred = self.forward(stem)
        val_loss = self.loss_function(y_pred, y_true)
        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, on_step=False)
        precision, recall = self.calc_precision_and_recall(y_pred, y_true, step="val")
        self.val_acc_stages(y_pred, y_true)
        acc_stages = self.val_acc_stages.compute()
        metric_dict = {f"val_S{s + 1}_acc": acc_stages[s] for s in range(len(acc_stages))}
        metric_dict["val_acc"] = metric_dict.pop(f"val_S{len(acc_stages)}_acc") # Renaming metric of last Stage
        self.log_dict(metric_dict, on_epoch=True, on_step=False)
        metric_dict["precision"] = precision
        metric_dict["recall"] = recall
        self._val_outputs.append(metric_dict)
        return metric_dict



    # def validation_epoch_end(self, outputs):
    def on_validation_epoch_end(self):    
        """
        Called at the end of validation to aggregate outputs
        :param outputs: list of individual outputs of each validation step
        :return:
        self.max_acc_last_stage = {"epoch": 0, "acc": 0}
        self.max_acc_global = {"epoch": 0, "acc": 0 , "stage": 0}
        """
        # val_acc_stage_last_epoch = torch.stack([o["val_acc"] for o in outputs]).mean()
        if not self._val_outputs:
            return    
        outputs = self._val_outputs
        vals = [
            o["val_acc"] if isinstance(o["val_acc"], torch.Tensor)
            else torch.tensor(o["val_acc"], device=self.device)
            for o in outputs]
        val_acc_stage_last_epoch = torch.stack(vals).mean()
        
        if val_acc_stage_last_epoch > self.max_acc_last_stage["acc"]:
            self.max_acc_last_stage["acc"] = val_acc_stage_last_epoch
            self.max_acc_last_stage["epoch"] = self.current_epoch

        self.log("val: max acc last Stage", self.max_acc_last_stage["acc"])
        self.log_average_precision_recall(outputs, step="val")
        self._val_outputs.clear()

## def test_step (reg): start
    '''def test_step(self, batch, batch_idx):
        stem, y_hat, y_true = batch
        y_pred = self.forward(stem)
        val_loss = self.loss_function(y_pred, y_true)
        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, on_step=False)
        precision, recall = self.calc_precision_and_recall(y_pred, y_true, step="test")
        self.val_acc_stages(y_pred, y_true)
        acc_stages = self.val_acc_stages.compute()
        metric_dict = {f"test_S{s + 1}_acc": acc_stages[s] for s in range(len(acc_stages))}
        metric_dict["test_acc"] = metric_dict.pop(f"test_S{len(acc_stages)}_acc") # Renaming metric of last Stage
        self.log_dict(metric_dict, on_epoch=True, on_step=False)
        metric_dict["precision"] = precision
        metric_dict["recall"] = recall
        # return metric_dict
        self._test_outputs.append(metric_dict)
        return metric_dict
## def test_step (reg): end

## def on_test_epoch_end (reg): start
    # def test_epoch_end(self, outputs):
    def on_test_epoch_end(self):
        if not self._test_outputs:
            return
        outputs = self._test_outputs
        test_acc_tensors = []
        for o in outputs:
            val = o["test_acc"]
            if isinstance(val, torch.Tensor):
                test_acc_tensors.append(val)
            else:
                test_acc_tensors.append(torch.tensor(val, device=self.device))
        test_acc = torch.stack(test_acc_tensors).mean()
        self.log("test_acc", test_acc)
        self.log_average_precision_recall(outputs, step="test")
        self._test_outputs.clear()'''
## def on_test_epoch_end (reg): end

## def test_step (MC Dropout): start
    def test_step(self, batch, batch_idx):
        """
        Test-Schritt mit MC-Dropout: sammelt Entropie-Werte und loggt Standards.
        """
        stem, _, y_true = batch
        # MC Dropout: Mehrfache Vorhersagen
        mean_probs, std_probs = mc_predict(self, stem, n_samples=20)
        y_pred = mean_probs  # MC Dropout: benutze Mittel-Probs für Metriken

        # Loss & Accuracy/Precision/Recall wie gewohnt
        val_loss = self.loss_function(y_pred, y_true)
        self.log("test_loss", val_loss, on_step=False, on_epoch=True)
        precision, recall = self.calc_precision_and_recall(y_pred, y_true, step="test")
        self.val_acc_stages(y_pred, y_true)
        acc_stages = self.val_acc_stages.compute()
        metric_dict = {f"test_S{s + 1}_acc": acc_stages[s] for s in range(len(acc_stages))}
        metric_dict["test_acc"] = metric_dict.pop(f"test_S{len(acc_stages)}_acc")
        metric_dict["precision"] = precision
        metric_dict["recall"]    = recall
        for c, phase in enumerate(self.dataset.class_labels):
            mask = (y_true.squeeze() == c)                          # Bool-Maske für Phase c
            for s in range(len(acc_stages)):
                #vals   = entropy[s, 0, mask]                          
                vals = std_probs[s, 0, c, mask]
                mean_u = vals.mean() if vals.numel()>0 else torch.tensor(0.0, device=self.device)
                metric_dict[f"unc_stage{s+1}_{phase}"] = mean_u     # z.B. "unc_stage1_Preparation"

        
        # MC Dropout: Entropie für finale Auswertung speichern
        self._test_outputs.append(metric_dict)
        return metric_dict
## def test_step (MC Dropout): end
  
## def on_test_epoch_end (MC Dropout): start
    # def test_epoch_end(self, outputs):
    def on_test_epoch_end(self):
        """
        Einmalige Auswertung nach Test: Druckt und loggt Unsicherheit pro Phase.
        """
        outputs = self._test_outputs
        if not outputs:
            return
        # MC Dropout: Entropie über alle Batches zusammenführen
        test_acc_tensors = []
        for o in outputs:
            val = o["test_acc"]
            if isinstance(val, torch.Tensor):
                test_acc_tensors.append(val)
            else:
                test_acc_tensors.append(torch.tensor(val, device=self.device))
        test_acc = torch.stack(test_acc_tensors).mean()
        self.log("test_acc", test_acc)
        self.log_average_precision_recall(outputs, step="test")

        # --- MC Dropout: Unsicherheits-Aggregation über alle Batches ---
        # Sammle alle uncertainty-Keys aus dem ersten Batch-Dict
        unc_keys = [k for k in outputs[0].keys() if k.startswith("unc_stage")]
        mean_unc = {}
        for key in unc_keys:
            # Werte für diese Phase/Stage über alle Batches
            vals = []
            for o in outputs:
                v = o[key]
                vals.append(v if isinstance(v, torch.Tensor) else torch.tensor(v, device=self.device))
            stacked = torch.stack(vals)
            mean_unc[key] = stacked.mean()                         # MC Dropout: Mittelung über Test-Set

        # Logge die gemittelten Unsicherheiten
        self.log_dict(mean_unc, on_epoch=True, on_step=False)

        # Aufräumen
        self._test_outputs.clear()
## def on_test_epoch_end (MC Dropout): end




    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(),
                               lr=self.hparams.learning_rate)
        return [optimizer]  #, [scheduler]

    
    ''' def __dataloader(self, split=None):
        dataset = self.dataset.data[split]
        should_shuffle = False
        if split == "train":
            should_shuffle = True
        # when using multi-node (ddp) we need to add the  datasampler
        train_sampler = None
        if self.use_ddp:
            train_sampler = DistributedSampler(dataset)
            should_shuffle = False
        print(f"split: {split} - shuffle: {should_shuffle}")
        loader = DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,
            shuffle=should_shuffle,
            sampler=train_sampler,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
        )
        return loader '''
    
    def __dataloader(self, split: str):
        # veraltet: __dataloader mit DistributedSampler
        shuffle = (split == "train")
        return DataLoader(
            dataset=self.dataset.data[split],
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            pin_memory=True
            )

    def train_dataloader(self):
        #dataloader = self.__dataloader(split="train")
        dataloader = self.__dataloader("train")
        logging.info("training data loader called - size: {}".format(
            len(dataloader.dataset)))
        return dataloader

    def val_dataloader(self):
        # dataloader = self.__dataloader(split="val")
        dataloader = self.__dataloader("val")
        logging.info("validation data loader called - size: {}".format(
            len(dataloader.dataset)))
        return dataloader

    def test_dataloader(self):
        # dataloader = self.__dataloader(split="test")
        dataloader = self.__dataloader("test")
        logging.info("test data loader called  - size: {}".format(
            len(dataloader.dataset)))
        return dataloader

    @staticmethod
    def add_module_specific_args(parser):  # pragma: no cover
        regressiontcn = parser.add_argument_group(
            title='regression tcn specific args options')
        regressiontcn.add_argument("--learning_rate",
                                   default=0.001,
                                   type=float)
        regressiontcn.add_argument("--optimizer_name",
                                   default="adam",
                                   type=str)
        regressiontcn.add_argument("--batch_size", default=1, type=int)
        regressiontcn.add_argument("--focal_gamma", default=2.0, type=float, help="Gamma-Parameter für Focal Loss")  # focalloss_new

        return parser
