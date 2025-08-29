import logging
import torch
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import Sampler      # new mixedDataLoader

from torch.utils.data import WeightedRandomSampler  # new weightedDataLoader
import pytorch_lightning as pl
# from pytorch_lightning.core.lightning import LightningModule # veraltet
from pytorch_lightning import LightningModule
from torch import nn
from pycm import ConfusionMatrix
import numpy as np
import pickle
from torchmetrics import Accuracy, FBetaScore, Precision, Recall

# ---------------------
# MixedSampler: majority once, minority weighted oversampling
# ---------------------
class MixedSampler(Sampler):  # new mixedDataLoader
    def __init__(self, dataset, minority_class_ids, minority_class_weights, majority_class_ids, extra_samples):  # new mixedDataLoader
        # self.dataset = dataset  # new mixedDataLoader
        # Indizes für Klassen trennen  # new mixedDataLoader
        # self.majority_indices = [i for i, (_, label, _) in enumerate(dataset) if label in majority_class_ids]  # new mixedDataLoader
        # self.minority_indices = [i for i, (_, label, _) in enumerate(dataset) if label in minority_class_ids]  # new mixedDataLoader
        # Gewichtung für minority_indices
        # weights = []  # new mixedDataLoader
        # for idx in self.minority_indices:  # new mixedDataLoader
        #    _, label, _ = dataset[idx]  # new mixedDataLoader
        #    weights.append(minority_class_weights[minority_class_ids.index(label)])  # new mixedDataLoader
        self.dataset = dataset
        df = dataset.df                                                          # new mixedDataLoader
        lbl = dataset.label_col
        self.majority_indices = df.index[df[lbl].isin(majority_class_ids)].tolist()  # new mixedDataLoader
        self.minority_indices = df.index[df[lbl].isin(minority_class_ids)].tolist()  # new mixedDataLoader
        weights = [minority_class_weights[minority_class_ids.index(int(df.loc[i, lbl]))] for i in self.minority_indices] 
        self.minority_sampler = torch.utils.data.WeightedRandomSampler(  # new mixedDataLoader
            weights=weights,  # new mixedDataLoader
            num_samples=extra_samples,  # new mixedDataLoader
            replacement=True  # new mixedDataLoader
        )  # new mixedDataLoader
    def __iter__(self):  # new mixedDataLoader
        # yield majority indices exactly once
        for idx in self.majority_indices:  # new mixedDataLoader
            yield idx  # new mixedDataLoader
        # yield oversampled minority indices
        for pos in self.minority_sampler:  # new mixedDataLoader
            yield self.minority_indices[pos]  # new mixedDataLoader
    def __len__(self):  # new mixedDataLoader
        return len(self.majority_indices) + self.minority_sampler.num_samples  # new mixedDataLoader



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
        self.ce_loss = nn.CrossEntropyLoss(weight=torch.from_numpy(self.dataset.class_weights).float())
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
        self.test_precision_phase = Precision(task="multiclass", average="none", num_classes=7)
        self.test_recall_phase    = Recall(   task="multiclass", average="none", num_classes=7)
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
        #self.log("test_acc_phase", self.test_acc_phase, on_epoch=True, on_step=True)
        mask = np.isin(vid_idx_raw, self.dataset.eval_vids)
        if mask.any():
            preds  = y_hat.argmax(dim=1)[mask]
            labels = y_phase[mask]
            self.test_acc_phase.   update(preds, labels)
            self.test_precision_phase.update(preds, labels)
            self.test_recall_phase.   update(preds, labels)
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

    


        self.log("test_acc_train", np.mean([self.test_acc_per_video[x] for x in self.dataset.vids_for_training]), on_epoch=True)
        self.log("test_acc_val",   np.mean([self.test_acc_per_video[x] for x in self.dataset.vids_for_val]),      on_epoch=True)
        self.log("test_acc_test",  np.mean([self.test_acc_per_video[x] for x in self.dataset.vids_for_test]),     on_epoch=True)
        self.log("test_acc",       float(self.test_acc_phase.compute()),                                           on_epoch=True)

        # clear stored outputs nach Epoch-Ende
        self.test_outputs.clear()

                # new prec rec: log precision and recall per phase
        per_phase_p = self.test_precision_phase.compute()  # new prec rec
        per_phase_r = self.test_recall_phase.compute()  # new prec rec
        for i, phase in enumerate(self.dataset.class_labels):  # new prec rec
            self.log(f"test_precision_{phase}", per_phase_p[i], on_epoch=True)  # new prec rec
            self.log(f"test_recall_{phase}", per_phase_r[i], on_epoch=True)  # new prec rec

        self.test_precision_phase.reset()
        self.test_recall_phase.reset()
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

    # original data loader: start
    '''def __dataloader(self, split=None):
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
        return loader'''
    # original data loader: end

    # weighted data loader: start
    """def __dataloader(self, split=None):
        dataset = self.dataset.data[split]  # :contentReference[oaicite:2]{index=2}:contentReference[oaicite:3]{index=3}
        # Batch-Size-Limit
        if self.hparams.batch_size > self.hparams.model_specific_batch_size_max:
            print(
                f"The chosen batchsize is too large ({self.hparams.batch_size}), "
                f"reducing to {self.hparams.model_specific_batch_size_max}"
            )
            self.hparams.batch_size = self.hparams.model_specific_batch_size_max

        worker = self.hparams.num_workers
        if split == "test":
            worker = 0  # deterministic order für Extraktion

        # Train-Sampler für Minority-Oversampling
        if split == "train":
            '''labels = self.dataset.df["train"][self.dataset.label_col].tolist()  # new weightedDataLoader
            from collections import Counter  # new weightedDataLoader
            counts = Counter(labels)          # new weightedDataLoader
            total  = sum(counts.values())     # new weightedDataLoader
            class_weights = {cls: total/count for cls, count in counts.items()}  # new weightedDataLoader
            print("Klassen-Gewichte:", class_weights)  
            sample_weights = [class_weights[label] for label in labels]'''          # new weightedDataLoader
            class_weights = dict(enumerate(self.hparams.custom_class_weights))
            labels = self.dataset.df["train"][self.dataset.label_col].tolist()
            sample_weights = [class_weights[label] for label in labels]
            sampler = WeightedRandomSampler(                                      # new weightedDataLoader
                weights=sample_weights,                                           # new weightedDataLoader
                num_samples=len(sample_weights),                                  # new weightedDataLoader
                replacement=True                                                  # new weightedDataLoader
            )  # new weightedDataLoader
            loader = DataLoader(                                                  # new weightedDataLoader
                dataset=dataset,                                                  # new weightedDataLoader
                batch_size=self.hparams.batch_size,                               # new weightedDataLoader
                sampler=sampler,                                                  # new weightedDataLoader
                num_workers=worker,                                               # new weightedDataLoader
                pin_memory=True                                                   # new weightedDataLoader
            )  # new weightedDataLoader
            return loader  # new weightedDataLoader

        # Val/Test: normales Sampling
        if split == "val" or split == "test":
            shuffle = False
        else:
            shuffle = True
        print(f"split: {split} - shuffle: {shuffle}")

        loader = DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=worker,
            pin_memory=True,
        )
        return loader"""
    # weighted data loader: end

    # weighted data loader 2: start
 
    def __dataloader(self, split=None):
        dataset = self.dataset.data[split]
        if self.hparams.batch_size > self.hparams.model_specific_batch_size_max:
            print(
                f"The chosen batchsize is too large ({self.hparams.batch_size}), "
                f"reducing to {self.hparams.model_specific_batch_size_max}"
            )
            self.hparams.batch_size = self.hparams.model_specific_batch_size_max
        worker = self.hparams.num_workers
        if split == "test":
            worker = 0

        # Train: MixedSampler für Minority-Oversampling
        if split == "train":
            # Konfig: Minority-Klassen und Gewichte aus YAML  # new mixedDataLoader
            minority_ids = self.hparams.minority_class_ids  # new mixedDataLoader
            minority_w  = self.hparams.minority_class_weights  # new mixedDataLoader
            majority_ids = self.hparams.majority_class_ids  # new mixedDataLoader
            # Anzahl Extra-Samples für Minority (hier z.B. Differenz)  # new mixedDataLoader
            extra = self.hparams.extra_minority_samples  # new mixedDataLoader
            sampler = MixedSampler(  # new mixedDataLoader
                dataset, minority_ids, minority_w, majority_ids, extra  # new mixedDataLoader
            )  # new mixedDataLoader
            return DataLoader(  # new mixedDataLoader
                dataset=dataset,  # new mixedDataLoader
                batch_size=self.hparams.batch_size,  # new mixedDataLoader
                sampler=sampler,  # new mixedDataLoader
                num_workers=worker,  # new mixedDataLoader
                pin_memory=True  # new mixedDataLoader
            )  # new mixedDataLoader

        # Val/Test: normales Sampling
        if split == "val" or split == "test":
            shuffle = False
        else:
            shuffle = True
        print(f"split: {split} - shuffle: {shuffle}")
        return DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=worker,
            pin_memory=True,
        )   

    # weighted data loader 2: end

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
        #cholec_fe_module.add_argument("--custom_class_weights", nargs='+', type=float, help="Manuelle Gewichte für DataLoader pro Klasse")
        cholec_fe_module.add_argument("--minority_class_ids", nargs='+', type=int, help="IDs der Minderheitsklassen, z.B. 1 3 5 6 7")  # new mixedDataLoader
        cholec_fe_module.add_argument("--minority_class_weights", nargs='+', type=float, help="Gewichte für jede Minderheitsklasse")  # new mixedDataLoader
        cholec_fe_module.add_argument("--majority_class_ids", nargs='+', type=int, help="IDs der Mehrheitsklassen, z.B. 2 4")  # new mixedDataLoader
        cholec_fe_module.add_argument("--extra_minority_samples", type=int, help="Anzahl zusätzlicher Minority-Samples pro Epoche")  # new mixedDataLoader
        return parser
