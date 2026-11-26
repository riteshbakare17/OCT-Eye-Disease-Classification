# Viva Guide: OCT Eye Disease Classification

Answers are in simple language. Re-phrase them in your own words, and only quote numbers that
come from YOUR `results/` folder.

## A. Project overview
**Q1. What does your project do?**
It takes a retinal OCT image and classifies it into CNV, DME, DRUSEN or NORMAL using a CNN
(MobileNetV3Large with transfer learning). It also shows a Grad-CAM heat-map and runs in a Streamlit web app.

**Q2. What is OCT?**
Optical Coherence Tomography uses light to capture cross-sectional pictures of the retina. It shows retinal layers, so fluid, swelling or deposits can be seen without surgery.

**Q3. What do the four classes mean?**
CNV: abnormal new blood vessels under the retina. DME: swelling of the macula due to diabetes. DRUSEN: yellow deposits under the retina, associated with age-related macular degeneration. NORMAL: regular layers, no fluid.

**Q4. Is your model a medical diagnosis tool?**
No. It is an academic demonstration. It is not clinically validated and cannot replace an ophthalmologist.

## B. CNN fundamentals
**Q5. What is a CNN and why use it for images?**
A CNN uses small filters that slide over the image to detect patterns. It shares the same filter across the whole image, so it needs far fewer parameters than a fully connected network and it finds a pattern wherever it appears.

**Q6. What is convolution?**
Sliding a small matrix (a filter, e.g. 3x3) over the image and computing a weighted sum at every position. The result is a feature map showing where that pattern occurs.

**Q7. What is pooling?**
It shrinks feature maps by summarising small regions (max or average). It reduces computation and makes the network less sensitive to small shifts. We use *global average pooling* at the end, which turns each 7x7 feature map into one number.

**Q8. What does the activation function do?**
It adds non-linearity so the network can learn complex patterns. MobileNetV3 uses ReLU and hard-swish; the output layer uses softmax.

## C. Transfer learning and MobileNetV3
**Q9. What is transfer learning?**
Reusing a network trained on a large dataset (ImageNet) for a new task. The early layers (edges, textures) are generic, so we keep them and train only what is needed for OCT.

**Q10. Why transfer learning here?**
It needs less data and time than training from scratch, and usually generalises better on medium-sized datasets.

**Q11. Why MobileNetV3Large?**
It is lightweight (about 3 million parameters without the top), fast on a laptop CPU/GPU and a good feature extractor. It uses depthwise-separable convolutions, squeeze-and-excitation blocks and hard-swish activations.

**Q12. What is `include_top=False`?**
It removes the original 1000-class ImageNet classifier so we can attach our own 4-class head. (The original project kept the 1000-class output and added a 4-unit layer on top, which is poor design.)

**Q13. What is fine-tuning and why two stages?**
Stage 1 trains only the new head with the backbone frozen. Stage 2 unfreezes the top 30 backbone layers with a tiny learning rate (1e-5). Doing it in this order stops the untrained head from sending big, damaging gradients into pretrained layers. BatchNorm layers stay frozen because their statistics are unstable with small batches.

## D. Data and preprocessing
**Q14. How are images preprocessed?**
Converted to RGB, bilinear-resized to 224x224, fed as raw 0-255 pixels. MobileNetV3 has a built-in rescaling layer, so no extra normalisation is applied. Training, evaluation and the app all use the same function.

**Q15. Why must preprocessing be identical at training and inference?**
The network learns with inputs in a specific range and size. A different preprocessing at prediction time silently degrades results.

**Q16. What is data augmentation? What did you use?**
Randomly modifying training images to create variety: ~5 degree rotation, 5% shifts, 10% zoom, small contrast change. Only on the training set. I avoided vertical flips and strong distortions because the order of retinal layers matters.

**Q17. Why train/validation/test splits?**
Train: learn weights. Validation: tune and stop training (early stopping). Test: used once at the end for an unbiased estimate. Using the test set for decisions would make the result optimistic.

**Q18. What is data leakage and how did you check it?**
Leakage is when information from the test/validation data is present in training, e.g. images of the same patient in both. OCT slices from one patient look alike, so accuracy is inflated. The filenames contain a patient ID, so `validate_dataset.py` checks for patients appearing in more than one split, and `make_patient_split.py` splits whole patients. If IDs are not available, I must say patient-level separation cannot be verified.

## E. Training
**Q19. Explain softmax and cross-entropy.**
Softmax converts the 4 raw scores into probabilities that sum to 1. Cross-entropy loss is -log(probability given to the true class): it is small when the model is confident and right, and large when confident and wrong.

**Q20. Which optimizer and learning rate?**
Adam; 1e-3 for the head, 1e-5 for fine-tuning. Smaller rates protect pretrained weights.

**Q21. What is overfitting? How did you reduce it?**
The model memorises training data and does poorly on new data (training accuracy much higher than validation). Remedies used: dropout (30%), augmentation, transfer learning, early stopping, and keeping the best checkpoint by validation loss.

**Q22. What are early stopping and checkpointing?**
Early stopping ends training when validation loss stops improving. Checkpointing saves the best weights, so we use the best epoch, not the last.

**Q23. How did you handle class imbalance?**
NORMAL and CNV have many more images than DME and DRUSEN (check your own counts in `models/model_metadata.json`). I used class weights `total / (4 x class_count)` so rare classes count more in the loss, and I report per-class metrics rather than accuracy alone.

## F. Evaluation
**Q24. What is a confusion matrix?**
A table of true class (rows) against predicted class (columns). The diagonal is correct predictions; off-diagonal cells show which classes get confused.

**Q25. Explain accuracy, precision, recall and F1.**
Accuracy: fraction of all images correct. Precision of a class: of the images I called X, how many truly were X. Recall of a class: of the true X images, how many I found. F1: harmonic mean of precision and recall, high only when both are high.

**Q26. Why is accuracy alone not enough?**
With imbalanced classes a model can score well by favouring big classes. Per-class recall/F1 and the confusion matrix expose weaknesses. In medicine, missing a disease (low recall) and false alarms (low precision) have different costs.

**Q27. What is ROC-AUC?**
The ROC curve plots true-positive rate against false-positive rate across thresholds; the area under it (AUC) summarises how well a class is separated from the others (1.0 perfect, 0.5 chance). I use one-vs-rest for the 4 classes.

## G. Explainability
**Q28. What is Grad-CAM?**
It highlights regions of the image that most increased the score of the predicted class. It takes the last convolutional feature maps, weights each map by the average gradient of the class score, sums them and keeps positive values.

**Q29. What are Grad-CAM's limitations?**
Low resolution (7x7), shows where the *model* looked not where the disease is, can highlight irrelevant regions even when right, and is not validated against expert annotations.

## H. Deployment and limits
**Q30. How is the model saved and loaded?**
Saved as `oct_mobilenetv3.keras` with `model_metadata.json` (class order, input size, library versions). The app loads it once using `st.cache_resource` and verifies input shape, output size and class order.

**Q31. Why not load the model for every prediction?**
Loading takes seconds and wastes memory; caching loads it once per server.

**Q32. What are the limitations of medical AI shown by your project?**
Not clinically validated; trained on limited centres/devices; one 2D slice without clinical context; always outputs one of four classes even for non-OCT images; confidence is not true probability; possible dataset bias and leakage.

**Q33. How would you improve the project?**
Patient-level cross-validation, external test data, calibration, out-of-distribution detection, other backbones, and clinician review.

**Q34. What if the examiner asks about your accuracy?**
Quote only the values in your `results/test_metrics.json`, mention whether you trained on the full dataset or a subset, and add that high test accuracy on a public dataset does not prove clinical usefulness.

**Q35. What did you change from the original GitHub project?**
Fixed the model head (`include_top=False`), added two-stage training, class weights, early stopping, one shared preprocessing/inference path, dataset and leakage checks, evaluation reports, Grad-CAM, safer app and neutral educational text instead of treatment advice.
