import java.util.Random;

/*
 Main part of project

 What the network is meant to achieve:
 - Take inputs of x and y coordinates
 - Process them through a hidden layer
 - Produce a prediction between 0 and 1
 - Compare prediction against the correct label (island or ocean)
 - Adjust weights and biases to improve predictions

 Perceptron - a computational unit that takes inputs and produces an output
 Weight - determines the strength of connections between neurons
 Bias - adds to the weighted sum
 Activation functions - introduce non-linearity
 Gradient descent - adjusts weights to improve predictions

 Architecture: 2 - 8 - 1
 2 inputs (x,y), 8 hidden neurons and 1 output
*/

public class NeuralNetwork {

    // Stores weights and biases
    private double[][] inputWeights = new double[2][8];
    private double[] hiddenBiases = new double[8];
    private double[] outputWeights = new double[8];
    private double outputBias;

    // Random initialisation
    public NeuralNetwork() {

        Random random = new Random();

        // Initialise input weights with small positive and negative values
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 8; j++) {
                inputWeights[i][j] = (random.nextDouble() - 0.5) * 0.2;
            }
        }

        // Initialise hidden biases and output weights
        for (int i = 0; i < 8; i++) {
            hiddenBiases[i] = 0;
            outputWeights[i] = (random.nextDouble() - 0.5) * 0.2;
        }

        outputBias = 0;
    }

    // Forward propagation
    public double predict(double x, double y) {

        // Calculate weighted sums for hidden layer
        double[] hiddenSums = new double[8];

        for (int i = 0; i < 8; i++) {
            hiddenSums[i] = (inputWeights[0][i] * x)
                          + (inputWeights[1][i] * y)
                          + hiddenBiases[i];
        }

        // Apply ReLU activation
        for (int i = 0; i < 8; i++) {
            hiddenSums[i] = Math.max(0, hiddenSums[i]);
        }

        // Calculate output neuron's weighted sum
        double outputSum = 0;

        for (int i = 0; i < 8; i++) {
            outputSum += hiddenSums[i] * outputWeights[i];
        }

        outputSum += outputBias;

        // Apply sigmoid activation
        double prediction = 1.0 / (1.0 + Math.exp(-outputSum));

        return prediction;
    }

    // Loss function: Binary Cross-Entropy
    public double calculateLoss(double prediction, int actualLabel) {

        double target = actualLabel;

        // Prevent taking the logarithm of zero
        prediction = Math.max(1e-7, Math.min(1 - 1e-7, prediction));

        double loss = -(target * Math.log(prediction)
                     + (1 - target) * Math.log(1 - prediction));

        return loss;
    }

    // Backpropagation and gradient descent
    public void train(double x, double y, int actualLabel, double learningRate) {

        // 1. Set up arrays and variables
        double[] hiddenSumsBeforeRelu = new double[8];
        double[] hiddenOutputs = new double[8];

        double outputSum = 0;
        double prediction;

        // 2. Forward propagation

        // Calculate hidden layer weighted sums
        for (int i = 0; i < 8; i++) {

            hiddenSumsBeforeRelu[i] = inputWeights[0][i] * x
                                    + inputWeights[1][i] * y
                                    + hiddenBiases[i];

            hiddenOutputs[i] = Math.max(0, hiddenSumsBeforeRelu[i]);
        }

        // Calculate output weighted sum
        for (int i = 0; i < 8; i++) {
            outputSum += hiddenOutputs[i] * outputWeights[i];
        }

        outputSum += outputBias;

        // Apply sigmoid
        prediction = 1.0 / (1.0 + Math.exp(-outputSum));

        // 3. Calculate output error
        double outputError = prediction - actualLabel;

        // 4. Calculate output weight gradients
        double[] outputWeightGradients = new double[8];

        for (int i = 0; i < 8; i++) {
            outputWeightGradients[i] = outputError * hiddenOutputs[i];
        }

        // Calculate output bias gradient
        double outputBiasGradient = outputError;

        // 5. Calculate hidden errors
        double[] hiddenErrors = new double[8];

        for (int i = 0; i < 8; i++) {

            double reluDerivative;

            if (hiddenSumsBeforeRelu[i] > 0) {
                reluDerivative = 1.0;
            } else {
                reluDerivative = 0.0;
            }

            hiddenErrors[i] = outputError * outputWeights[i] * reluDerivative;
        }

        // 6. Calculate input weight gradients
        double[][] inputWeightGradients = new double[2][8];

        for (int i = 0; i < 8; i++) {

            inputWeightGradients[0][i] = hiddenErrors[i] * x;

            inputWeightGradients[1][i] = hiddenErrors[i] * y;
        }

        // 7. Calculate hidden bias gradients
        double[] hiddenBiasGradients = new double[8];

        for (int i = 0; i < 8; i++) {
            hiddenBiasGradients[i] = hiddenErrors[i];
        }

        // 8. Update weights and biases using gradient descent
        for (int i = 0; i < 8; i++) {

            outputWeights[i] -= learningRate * outputWeightGradients[i];

            hiddenBiases[i] -= learningRate * hiddenBiasGradients[i];

            inputWeights[0][i] -= learningRate * inputWeightGradients[0][i];

            inputWeights[1][i] -= learningRate * inputWeightGradients[1][i];
        }

        // Update output bias
        outputBias -= learningRate * outputBiasGradient;
    }
}