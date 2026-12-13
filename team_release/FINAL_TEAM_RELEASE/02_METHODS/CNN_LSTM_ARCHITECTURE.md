# CNN–LSTM architecture

For target hour t the model sees the six steps t−6 through t−1. At each step s the three grid channels are observed demand at s, s−24 and s−168. For a Friday 18:00 target, the final step contains Friday 17:00, Thursday 17:00 and the previous Friday 17:00. The first step is Friday 12:00 and its daily and weekly counterparts. The model receives a tensor of shape `(batch, 6, 3, 29, 16)`.

A CNN applies three shared 3 × 3 convolutional layers with widths 3→32→32→32, dilations 1, 1 and 2, and ReLU. It summarizes a 9 × 9 neighborhood at each time step. The same hidden-size-64 LSTM processes each cell’s six CNN embeddings in chronological order. Its recurrent state can represent rises and falls through recent hours. A 1 × 1 head and ReLU give one nonnegative demand estimate per cell with the training-active support applied. The trainable parameter counts are 19,392 convolutional, 25,088 recurrent and 65 head parameters, totaling 44,545.

An **epoch** is one pass through the optimizer’s examples. A **checkpoint** records the weights restored for prediction. Keeping the checkpoint with the lowest validation MSE allows generalization to determine the selected epoch. A patience of five allows short fluctuations before stopping.

![Original CNN–LSTM architecture](../04_FIGURES/cnn_lstm_architecture.png)
