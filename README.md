# GeoClassify — Neural Network from Scratch in Java

A simple feedforward neural network built entirely in Java to classify two-dimensional coordinates as either inside or outside a circular region.

The project explores the fundamentals of machine learning by implementing a neural network without dedicated machine-learning libraries. It covers data generation, forward propagation, activation functions, loss calculation, backpropagation, gradient descent and model evaluation.

---

## 1. Project Overview

GeoClassify trains a neural network to identify whether a coordinate lies inside a circular region, referred to as the *island*, or outside it, referred to as the *ocean*.

The network receives two numerical inputs:

- X coordinate
- Y coordinate

It processes these inputs through a hidden layer and produces a prediction between 0 and 1.

The prediction represents how likely the network considers the coordinate to be inside the island.

The model is trained using labelled examples generated from a mathematical equation. It is not directly given the equation during training; instead, it learns to approximate the boundary from the examples.

### The classification problem

The island is defined as a circle with:

- Centre: (0.5, 0.5)
- Radius: 0.15

A coordinate is classified as inside the island if:

\[
(x-0.5)^2+(y-0.5)^2\leq 0.0225
\]

The labels are:

| Label | Classification |
|---|---|
| 1 | Inside the island |
| 0 | Outside the island |

The objective is for the neural network to learn this circular boundary and correctly classify coordinates it has never encountered before.

---

## 2. Neural Network Architecture

GeoClassify uses a feedforward neural network with a 2–8–1 architecture.

This means it contains:

- 2 input neurons
- 8 hidden neurons
- 1 output neuron

### Architecture

**Input layer**

Receives the X and Y coordinates.

**Hidden layer**

Contains eight neurons. Each neuron receives both input values, applies weights and a bias, and then uses the ReLU activation function.

**Output layer**

Combines the hidden-layer outputs using another set of weights and a bias. A sigmoid activation function converts the result into a value between 0 and 1.

### Parameters

The network contains 33 trainable parameters:

| Parameter | Quantity | Purpose |
|---|---:|---|
| Input weights | 16 | Connect the two inputs to eight hidden neurons |
| Hidden biases | 8 | Adjust the weighted sums of hidden neurons |
| Output weights | 8 | Connect hidden neurons to the output |
| Output bias | 1 | Adjust the final output |

The weights and biases are initially assigned random values and adjusted during training.

The eight-neuron hidden layer was selected as a relatively simple starting architecture that can learn a nonlinear decision boundary.

---

## 3. How the Neural Network Works

The network uses several stages to transform coordinates into predictions.

### 3.1 Forward Propagation

Forward propagation is the process of passing input data through the network to produce a prediction.

**Step 1: Input**

The network receives two values:

\[
Input=(x,y)
\]

**Step 2: Calculate hidden-layer weighted sums**

Each hidden neuron calculates a weighted sum of the inputs and adds its bias.

\[
z_i=(x\times w_{1i})+(y\times w_{2i})+b_i
\]

Where:

- \(x,y\) are the input coordinates.
- \(w_{1i},w_{2i}\) are the connection weights.
- \(b_i\) is the neuron's bias.

**Step 3: Apply ReLU activation**

The Rectified Linear Unit (ReLU) activation function is applied to each hidden neuron.

\[
ReLU(z)=\max(0,z)
\]

ReLU keeps positive values and converts negative values to zero.

It introduces non-linearity into the network, allowing it to learn more complex patterns than a simple linear model.

**Step 4: Calculate output weighted sum**

The eight hidden-layer outputs are multiplied by their respective output weights and added together.

The output bias is then added.

\[
z_{out}=\sum_{i=1}^{8}(h_i\times w_i)+b_{out}
\]

**Step 5: Apply sigmoid activation**

The sigmoid function converts the output into a value between 0 and 1.

\[
Sigmoid(z)=\frac{1}{1+e^{-z}}
\]

For example:

- A prediction of 0.9 indicates strong confidence that the point is inside the island.
- A prediction of 0.2 indicates that the point is likely outside the island.

The prediction can then be converted into a classification using a threshold of 0.5.

---

### 3.2 Loss Function — Binary Cross-Entropy

After producing a prediction, the network needs to measure how far it is from the correct answer.

GeoClassify uses Binary Cross-Entropy (BCE), which is appropriate for a classification problem with two possible labels.

The loss function compares the predicted value against the actual label.

\[
Loss=-[y\log(p)+(1-y)\log(1-p)]
\]

Where:

- \(y\) is the actual label (0 or 1).
- \(p\) is the network's prediction.

A prediction close to the correct label produces a low loss, while a confident incorrect prediction produces a much higher loss.

The objective of training is to reduce the average loss across the training dataset.

Predictions are also clipped slightly away from 0 and 1 when calculating the loss to prevent taking the logarithm of zero.

---

### 3.3 Backpropagation

Backpropagation is the process used to calculate how the network's weights and biases contributed to its prediction error.

It works backwards through the network, starting at the output neuron and moving towards the input layer.

The network calculates gradients, which indicate how changing each parameter would affect the loss.

**Step 1: Calculate output error**

Because the network uses sigmoid activation with binary cross-entropy loss, the output error simplifies to:

\[
OutputError=Prediction-Actual
\]

**Step 2: Calculate output weight gradients**

The output weight gradients are calculated by multiplying the output error by the corresponding hidden-layer output.

\[
Gradient=OutputError\times HiddenOutput
\]

**Step 3: Calculate hidden-layer errors**

The error is passed backwards through the output weights.

The derivative of ReLU is also considered:

- If the original weighted sum was positive, its derivative is 1.
- Otherwise, its derivative is 0.

This determines how much each hidden neuron contributed to the output error.

**Step 4: Calculate input weight and hidden bias gradients**

The hidden errors are multiplied by their corresponding input coordinates to calculate the input weight gradients.

The hidden bias gradients are equal to the corresponding hidden errors.

**Step 5: Update the parameters**

Once the gradients have been calculated, the weights and biases are adjusted using gradient descent.

\[
NewWeight=OldWeight-(LearningRate\times Gradient)
\]

This process allows the network to gradually improve its predictions.

---

### 3.4 Gradient Descent

Gradient descent is the optimisation algorithm used to update the network's parameters.

It uses the gradients calculated during backpropagation to adjust weights and biases in the direction that reduces the loss.

GeoClassify uses a learning rate of 0.01 in the current experiment.

The learning rate controls the size of each parameter update:

- A learning rate that is too large can cause unstable training.
- A learning rate that is too small can make training unnecessarily slow.

The training process repeats over multiple epochs until the network has had sufficient opportunities to learn from the dataset.

---

## 4. Data Generation and Training

The dataset contains 1,000 coordinate examples.

Each example consists of an X coordinate, a Y coordinate and its correct classification label.

### Initial approach: Random data generation

Initially, all coordinates were generated randomly within the range [0,1).

The mathematical circle equation was used to determine whether each coordinate was inside or outside the island.

This created a naturally distributed dataset.

However, this introduced a problem.

The island only occupies approximately 7.1% of the total coordinate space. Consequently, most randomly generated examples belonged to the ocean class.

This meant the network received significantly more examples of ocean than island.

The initial model achieved high accuracy but struggled to identify island points.

### Improvement: Balanced training data

To address this problem, the training dataset was changed to contain equal numbers of both classes:

| Class | Training examples |
|---|---:|
| Island | 500 |
| Ocean | 500 |
| Total | 1,000 |

Island coordinates are generated within the circular boundary.

Ocean coordinates are generated randomly, rejecting any points that fall inside the island.

The dataset is then shuffled so that the examples are mixed.

This technique is known as balanced sampling.

### Testing data

The testing dataset remains naturally distributed, containing randomly generated coordinates.

It is kept separate from the training dataset and is not used to update the network's parameters.

This allows the model to be evaluated on previously unseen examples.

---

## 5. Model Evaluation

After training, the network is evaluated using a separate dataset of 1,000 randomly generated coordinates.

Four evaluation measures are used.

### Accuracy

The percentage of all predictions that were correct.

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}\times100
\]

### Precision

The percentage of points predicted as island that were actually island points.

\[
Precision=\frac{TP}{TP+FP}\times100
\]

### Recall

The percentage of actual island points that the network successfully identified.

\[
Recall=\frac{TP}{TP+FN}\times100
\]

### Confusion matrix

The model also records four types of predictions:

| Result | Meaning |
|---|---|
| True Positive (TP) | Correctly identifies an island point |
| True Negative (TN) | Correctly identifies an ocean point |
| False Positive (FP) | Incorrectly identifies an ocean point as island |
| False Negative (FN) | Incorrectly identifies an island point as ocean |

---

## 6. Experimental Results

The following results were obtained from one run using:

- 1,000 balanced training examples.
- 1,000 naturally distributed testing examples.
- 100 training epochs.
- Learning rate of 0.01.
- A 2–8–1 neural network architecture.

### Test results

| Metric | Result |
|---|---:|
| Accuracy | 96.1% |
| Precision | 63.21% |
| Recall | 100% |
| True Positives | 67 |
| True Negatives | 894 |
| False Positives | 39 |
| False Negatives | 0 |

### Interpretation

The model successfully identified all 67 island points in the test dataset.

This resulted in a recall of 100%.

However, it also incorrectly classified 39 ocean points as island, reducing precision to approximately 63.21%.

The model therefore demonstrates a trade-off between precision and recall.

### Comparing the original and improved models

The initial model was trained using naturally distributed random data.

The improved model used balanced training data.

| Metric | Original model | Balanced model |
|---|---:|---:|
| Accuracy | 94.0% | 96.1% |
| Precision | 100% | 63.21% |
| Recall | 9.09% | 100% |
| True Positives | 6 | 67 |
| False Negatives | 60 | 0 |

Balancing the training dataset significantly improved the model's ability to identify island points.

However, it also increased false positives.

This demonstrates why accuracy alone is not sufficient when evaluating classification models, particularly when the classes are imbalanced.

*Note: These results are from individual random runs. Performance may vary because the initial parameters and generated datasets are random.*

---

## 7. Project Structure

The project is separated into four Java classes, each with a specific responsibility.

### Main.java

The entry point of the program.

It:

1. Generates the training dataset.
2. Generates a separate testing dataset.
3. Creates the neural network.
4. Creates the trainer.
5. Starts the training process.
6. Evaluates the trained network.

Main coordinates the other classes rather than containing the neural network calculations itself.

### TrainingData.java

Responsible for generating and storing the datasets.

It:

- Generates random coordinates.
- Determines whether coordinates are inside or outside the island.
- Generates balanced training data.
- Shuffles the training examples.
- Provides access to the coordinate and label arrays.

### NeuralNetwork.java

Contains the neural network's parameters and mathematical operations.

It implements:

- Random parameter initialisation.
- Forward propagation.
- ReLU activation.
- Sigmoid activation.
- Binary cross-entropy loss.
- Backpropagation.
- Gradient descent.

### Trainer.java

Responsible for managing the training and evaluation process.

It:

- Iterates through the training dataset.
- Calls the neural network's training method.
- Tracks average loss across epochs.
- Evaluates predictions on unseen data.
- Calculates accuracy, precision and recall.
- Records the confusion matrix results.

---

## 8. Technologies Used

- **Java** — Main programming language.
- **BlueJ** — Development environment.
- **GitHub** — Source code management and project documentation.

No dedicated machine-learning libraries were used to implement the neural network. The mathematical operations were programmed directly in Java.

---

## 9. How to Run the Project

### Requirements

- Java Development Kit (JDK).
- A Java compiler.

### Compilation

Open a terminal in the directory containing the four Java source files.

Compile:

```bash
javac Main.java TrainingData.java NeuralNetwork.java Trainer.java
```

Run:

```bash
java Main
```

The program will generate the datasets, train the neural network and display its testing results.

---

## 10. Limitations and Future Improvements

GeoClassify is an educational project designed to explore the fundamentals of neural networks. There are several areas where it could be improved.

### Potential improvements

**1. Visualisation**

Create a graphical representation of the coordinate space, displaying the actual island boundary alongside the network's predicted classifications.

This would make it possible to visually inspect how accurately the network has learned the circular boundary.

**2. Hyperparameter optimisation**

Experiment with different:

- Learning rates.
- Numbers of hidden neurons.
- Training epochs.
- Activation functions.

Compare the results to investigate how these choices affect performance.

**3. Improved parameter initialisation**

Investigate more suitable weight initialisation methods, such as He initialisation for ReLU networks.

**4. Repeated testing**

Run the network multiple times with different random initialisations and datasets.

Calculate average performance to obtain a more reliable measure of the model's effectiveness.

**5. Precision and recall optimisation**

Experiment with different classification thresholds and training strategies to investigate the balance between false positives and false negatives.

**6. Mini-batch gradient descent**

Extend the current training approach to process multiple examples before updating the parameters, rather than updating after each individual example.

---

## 11. Key Learning Outcomes

Through this project, I explored and implemented several fundamental machine-learning concepts:

- Understanding the architecture of feedforward neural networks.
- Implementing forward propagation.
- Understanding the purpose of weights and biases.
- Using ReLU and sigmoid activation functions.
- Implementing binary cross-entropy loss.
- Understanding gradients and backpropagation.
- Implementing gradient descent.
- Generating and balancing classification datasets.
- Evaluating models using accuracy, precision, recall and confusion matrices.
- Debugging and improving model performance through experimentation.

The project helped me understand how neural networks operate internally, rather than relying on high-level machine-learning libraries to perform the calculations.

---

## 12. Conclusion

GeoClassify demonstrates the implementation of a simple neural network from scratch in Java.

Starting with randomly initialised parameters, the network learns to classify two-dimensional coordinates by repeatedly making predictions, calculating errors and adjusting its weights and biases.

An important part of the development process was identifying the impact of imbalanced training data and implementing balanced sampling to improve the network's ability to recognise the minority class.

Although the model still has room for improvement, the project provided practical experience with the mathematical and programming foundations of machine learning.

**The main objective was not simply to produce a working classifier, but to understand and implement the processes that allow a neural network to learn from data.**
