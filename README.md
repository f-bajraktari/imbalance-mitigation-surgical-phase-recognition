# Video Data Imbalance Mitigation for Surgical Phase Recognition
Development and evaluation of methods to mitigate imbalanced data in deep learning-based surgical phase recognition during cholecystectomy


./original updated:
  - functioning TeCNO Code for Cuda 12.8 and Nightly Pytorch (February 2025)
  - class weights for Cross Entropy loss optional
  - utilizied for benchmark, weights, Interpolation and Phase specific fps sampling   

  
./focal:
  - functioning TeCNO code for Cuda 12.8 and Nightly Pytorch (February 2025)  
  - Cross Entropy Loss swapped out for Focal Loss in first and second stage


./in-code data augmentation:
  - functioning Code for Cuda 12.8 and Nightly Pytorch (February 2025)  
  - changes in first stage: increased data augmentation for minority phase frames


./in-code data augmentation add org:
  - functioning Code for Cuda 12.8 and Nightly Pytorch (February 2025)  
  - changes in first stage: increased data augmentation for minority phase frames + additional original images


./in-code resampling:
  - functioning Code for Cuda 12.8 and Nightly Pytorch (February 2025)  
  - changes in first stage: resampling for minority phase frames


./in-code data augmentation and resampling:
  - functioning Code for Cuda 12.8 and Nightly Pytorch (February 2025)  
  - changes in first stage: increased data augmentation and resampling for minority phase frames (combines in-code data augmentation and resampling)



  
./pre-code augmentation:
 - python scripts for pre-training image augmentation:
 	- phase specific fps sampling
	- interpolation


./eigene:
- useful python scripts for frame extraction and pkl-file creation and checks


**TeCNO:**
  - Splitting: 40-8-32
  - requirements.txt modified by ChatGPT, original file not sufficient


**Execution:** 
  - install python 3.12, create pyvenv and install requirements_update.txt (original requirements.txt is not sufficient and outdated)
  - create folder cholec80/dataframes
  - create folder TeCNO-master-*/logs
  - python eigene/create_dataframe_cr.py (change your input directory, original create_dataframe.py yields NaN values)
  - python eigene/checkdataframe2.py (change your input directory, checking for NaN values in dataframe, possibly editing labels afterwards)
  - login to wandb in terminal
  - python train.py -c modules/cnn/config/config_feature_extract.yml (first stage (cnn): change data_root and hyperparameters in config-file)
  - python train.py -c modules/mstcn/config/config_tcn.yml (second stage (mstcn): change data_root to output logs of cnn run, mind the date!)

**Cholec80 folder structure:**  
yourCholecDir/cholec80/...  
&nbsp;./cholec80_split_250px_25fps/...  
&nbsp;&nbsp;&nbsp;./video01/  
&nbsp;&nbsp;&nbsp;&nbsp;./00000.png  
&nbsp;&nbsp;&nbsp;&nbsp;./00001.png  
&nbsp;&nbsp;&nbsp;&nbsp;...  
&nbsp;&nbsp;&nbsp;./video02/  
&nbsp;&nbsp;&nbsp;...  
&nbsp;&nbsp;&nbsp;./video80  
&nbsp;./phase_annotations/...  
&nbsp;&nbsp;&nbsp;./video01-phase.txt  
&nbsp;&nbsp;&nbsp;...  
&nbsp;&nbsp;&nbsp;./video80-phase.txt  
&nbsp;./tool_annotations/...  
&nbsp;&nbsp;&nbsp;./video01-tool.txt  
&nbsp;&nbsp;&nbsp;...  
&nbsp;&nbsp;&nbsp;./video80-tool.txt  
&nbsp;./video_timestamps/...  
&nbsp;&nbsp;&nbsp;./video01-timestamp.txt  
&nbsp;...  
&nbsp;&nbsp;&nbsp;./video80-timestamp.txt  
&nbsp;./dataframes/...  
