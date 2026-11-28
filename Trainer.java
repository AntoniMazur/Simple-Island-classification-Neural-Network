/*
 trainer decides how often network will be trained by monitoring performance
 */


public class Trainer {

    private NeuralNetwork network;
    private TrainingData data;

    // Constructor
    public Trainer(NeuralNetwork network, TrainingData data) {
        this.network = network;
        this.data = data;
    }

    // Training loop
    public void trainNetwork(int epochs, double learningRate) {

        double[] xCoordinates = data.getXCoordinates();
        double[] yCoordinates = data.getYCoordinates();
        int[] labels = data.getIslandLabels();

        for (int epoch = 0; epoch < epochs; epoch++) {

            double totalLoss = 0;

            for (int i = 0; i < labels.length; i++) {

                double prediction = network.predict(
                    xCoordinates[i], yCoordinates[i]
                );

                totalLoss += network.calculateLoss(prediction, labels[i]);

                network.train(
                    xCoordinates[i],
                    yCoordinates[i],
                    labels[i],
                    learningRate
                );
            }

            double averageLoss = totalLoss / labels.length;

            System.out.println("Epoch: " + (epoch + 1)
                + " | Average Loss: " + averageLoss);
        }
    }

    // Evaluate using unseen data
    public void evaluate(TrainingData testData) {

        double[] xCoordinates = testData.getXCoordinates();
        double[] yCoordinates = testData.getYCoordinates();
        int[] labels = testData.getIslandLabels();

        int correctPredictions = 0;
        int truePositives = 0;
        int falseNegatives = 0;
        int falsePositives = 0;
        int trueNegatives = 0;

        for (int i = 0; i < labels.length; i++) {

            double prediction = network.predict(
                xCoordinates[i], yCoordinates[i]
            );

            int predictedLabel;

            if (prediction >= 0.5) {
                predictedLabel = 1;
            } else {
                predictedLabel = 0;
            }

            if (predictedLabel == labels[i]) {
                correctPredictions++;
            }

            if (predictedLabel == 1 && labels[i] == 1) {
                truePositives++;
            } else if (predictedLabel == 0 && labels[i] == 1) {
                falseNegatives++;
            } else if (predictedLabel == 1 && labels[i] == 0) {
                falsePositives++;
            } else {
                trueNegatives++;
            }
        }

        double accuracy = (double) correctPredictions / labels.length * 100;

        double precision = truePositives + falsePositives == 0
            ? 0
            : (double) truePositives / (truePositives + falsePositives) * 100;

        double recall = truePositives + falseNegatives == 0
            ? 0
            : (double) truePositives / (truePositives + falseNegatives) * 100;

        System.out.println("\n--- TEST RESULTS ---");
        System.out.println("Accuracy: " + accuracy + "%");
        System.out.println("Precision: " + precision + "%");
        System.out.println("Recall: " + recall + "%");
        System.out.println("True Positives: " + truePositives);
        System.out.println("False Negatives: " + falseNegatives);
        System.out.println("False Positives: " + falsePositives);
        System.out.println("True Negatives: " + trueNegatives);
    }
}