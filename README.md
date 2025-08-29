# KF-Data-Data Imbalance
Development and Evaluation of Methods to mitigate the effects of imbalanced data in Deep learning-based surgical phase recognition in cholecystectomy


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
