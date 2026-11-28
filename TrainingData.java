
import java.util.Random;

/*
 Generates training and testing data for the neural network.
*/

public class TrainingData {

    private double[] xCoordinates = new double[1000];
    private double[] yCoordinates = new double[1000];
    private int[] islandLabels = new int[1000];

    private Random random = new Random();

    // Generates a naturally distributed dataset (for testing)
    public void generateData() {

        for (int i = 0; i < 1000; i++) {

            double x = random.nextDouble();
            double y = random.nextDouble();

            xCoordinates[i] = x;
            yCoordinates[i] = y;

            if (isInsideIsland(x, y)) {
                islandLabels[i] = 1;
            } else {
                islandLabels[i] = 0;
            }
        }
    }

    // Generates a balanced dataset (for training)
    public void generateBalancedTrainingData() {

        // Generate 500 points inside the island
        for (int i = 0; i < 500; i++) {

            double angle = random.nextDouble() * 2 * Math.PI;

            // Square root ensures uniform distribution across the circle
            double radius = 0.15 * Math.sqrt(random.nextDouble());

            double x = 0.5 + radius * Math.cos(angle);
            double y = 0.5 + radius * Math.sin(angle);

            xCoordinates[i] = x;
            yCoordinates[i] = y;
            islandLabels[i] = 1;
        }

        // Generate 500 points outside the island
        for (int i = 500; i < 1000; i++) {

            double x;
            double y;

            // Keep generating until the point is outside the island
            do {
                x = random.nextDouble();
                y = random.nextDouble();
            } while (isInsideIsland(x, y));

            xCoordinates[i] = x;
            yCoordinates[i] = y;
            islandLabels[i] = 0;
        }

        // Shuffle the dataset so classes are mixed
        for (int i = 999; i > 0; i--) {

            int j = random.nextInt(i + 1);

            double tempX = xCoordinates[i];
            xCoordinates[i] = xCoordinates[j];
            xCoordinates[j] = tempX;

            double tempY = yCoordinates[i];
            yCoordinates[i] = yCoordinates[j];
            yCoordinates[j] = tempY;

            int tempLabel = islandLabels[i];
            islandLabels[i] = islandLabels[j];
            islandLabels[j] = tempLabel;
        }
    }

    // Checks whether a coordinate is inside the island
    private boolean isInsideIsland(double x, double y) {

        return Math.pow(x - 0.5, 2) + Math.pow(y - 0.5, 2) <= 0.0225;
    }

    // Getters
    public double[] getXCoordinates() {
        return xCoordinates;
    }

    public double[] getYCoordinates() {
        return yCoordinates;
    }

    public int[] getIslandLabels() {
        return islandLabels;
    }
}
