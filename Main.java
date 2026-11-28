/*
 Main class:
 Connects TrainingData, NeuralNetwork and Trainer.
 Runs the complete training and testing process.
*/

public class Main {

    public static void main(String[] args) {

        // Generate balanced training dataset
        TrainingData trainingData = new TrainingData();
        trainingData.generateBalancedTrainingData();

        // Generate separate, randomly distributed testing dataset
        TrainingData testData = new TrainingData();
        testData.generateData();

        // Create neural network
        NeuralNetwork network = new NeuralNetwork();

        // Create trainer and connect it to the network and training data
        Trainer trainer = new Trainer(network, trainingData);

        // Train the neural network
        System.out.println("--- TRAINING STARTED ---");

        trainer.trainNetwork(100, 0.01);

        // Evaluate the trained network on unseen data
        System.out.println("\n--- TESTING STARTED ---");

        trainer.evaluate(testData);

        System.out.println("\n--- PROJECT COMPLETE ---");
    }
}
