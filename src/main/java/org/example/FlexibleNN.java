package org.example;
import java.util.Random;
public class FlexibleNN {
    private int[] layerSizes;        // inputs,  hidden,  outputs
    private double[][][] weights;    // weights[layer][from][to]
    private double[][] biases;       // biases[layer][neuron]
    private double[][] activations;  // Store activations for backprop
    private double[][] zValues;      // Pre-activation values (for ReLU derivative)
    private double[][][] weightVelocities;
    private double[][] biasVelocities;
    private double learningRate = 0.3;  // Balanced learning rate
    private double momentum = 0.5;      // Moderate momentum
    public FlexibleNN(int... layers) {
        this.layerSizes = layers;
        this.activations = new double[layers.length][];
        this.zValues = new double[layers.length][];
        // Allocate space for each layer
        for (int i = 0; i < layers.length; i++) {
            activations[i] = new double[layers[i]];
            zValues[i] = new double[layers[i]];
        }
        // Adjust learning rate based on network depth
        int numHiddenLayers = layers.length - 2;
        if (numHiddenLayers >= 3) {
            // Deep network: higher learning rate needed
            learningRate = 1.0;
            momentum = 0.7;
        }
        initializeWeights();
    }
    private void initializeWeights() {
        Random rand = new Random();
        int numLayers = layerSizes.length;
        // We have (numLayers - 1) weight matrices
        // One for each connection between layers
        weights = new double[numLayers - 1][][];
        biases = new double[numLayers - 1][];
        weightVelocities = new double[numLayers - 1][][];
        biasVelocities = new double[numLayers - 1][];
        for (int layer = 0; layer < numLayers - 1; layer++) {
            int inputSize = layerSizes[layer];
            int outputSize = layerSizes[layer + 1];
            // Xavier initialization for better training
            double scale = Math.sqrt(2.0 / inputSize);
            weights[layer] = new double[inputSize][outputSize];
            biases[layer] = new double[outputSize];
            weightVelocities[layer] = new double[inputSize][outputSize];
            biasVelocities[layer] = new double[outputSize];
            // Initialize weights
            for (int i = 0; i < inputSize; i++) {
                for (int j = 0; j < outputSize; j++) {
                    weights[layer][i][j] = rand.nextGaussian() * scale;
                }
            }
            // Initialize biases
            for (int j = 0; j < outputSize; j++) {
                biases[layer][j] = 0.0;  // Common to initialize biases to 0
            }
        }
    }
    private double relu(double x) {
        return Math.max(0, x);
    }
    private double reluDeriv(double z) {
        return z > 0 ? 1.0 : 0.0;
    }
    private double[] softmax(double[] inputs) {
        double max = inputs[0];
        for (double val : inputs) {
            if (val > max) max = val;
        }
        double[] exp = new double[inputs.length];
        double sum = 0;
        for (int i = 0; i < inputs.length; i++) {
            exp[i] = Math.exp(inputs[i] - max);
            sum += exp[i];
        }
        for (int i = 0; i < inputs.length; i++) {
            exp[i] /= sum;
        }
        return exp;
    }
    public double[] forward(double[] input) {
        // Set input layer
        activations[0] = input.clone();
        // Forward through each layer
        for (int layer = 0; layer < weights.length; layer++) {
            int inputSize = layerSizes[layer];
            int outputSize = layerSizes[layer + 1];
            // Compute weighted sum + bias for each neuron
            for (int j = 0; j < outputSize; j++) {
                double sum = biases[layer][j];
                for (int i = 0; i < inputSize; i++) {
                    sum += activations[layer][i] * weights[layer][i][j];
                }
                zValues[layer + 1][j] = sum;

                // Apply activation function
                if (layer == weights.length - 1) {
                    // Last layer: store raw values for softmax
                    activations[layer + 1][j] = sum;
                } else {
                    // Hidden layers: use ReLU
                    activations[layer + 1][j] = relu(sum);
                }
            }
        }
        int outputLayer = layerSizes.length - 1;
        double[] softmaxOutput = softmax(activations[outputLayer]);
        System.arraycopy(softmaxOutput, 0, activations[outputLayer], 0, softmaxOutput.length);
        return softmaxOutput;
    }
    public void trainCompare(int epochs) {
        double[][] inputs = new double[100][2];
        double[][] targets = new double[100][3];
        int idx = 0;
        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < 10; j++) {
                double x1 = i / 9.0;  // Scale to 0-1
                double x2 = j / 9.0;
                inputs[idx][0] = x1;
                inputs[idx][1] = x2;

                double diff = Math.abs(x1 - x2);
                double margin = 0.1;  // Equal band
                if (diff < margin) {
                    //  Equal
                    targets[idx] = new double[]{0, 1, 0};  // [G, E, L]
                } else if (x1 > x2) {
                    // Greater
                    targets[idx] = new double[]{1, 0, 0};
                } else {
                    // Less
                    targets[idx] = new double[]{0, 0, 1};
                }
                idx++;
            }
        }
        trainDataset(inputs, targets, epochs);
    }
    private void backward(double[] target) {
        int numLayers = layerSizes.length;
        double[][] deltas = new double[numLayers][];

        for (int i = 0; i < numLayers; i++) {
            deltas[i] = new double[layerSizes[i]];
        }
        int outputLayer = numLayers - 1;
        for (int i = 0; i < layerSizes[outputLayer]; i++) {
            deltas[outputLayer][i] = activations[outputLayer][i] - target[i];
        }
        for (int layer = numLayers - 2; layer > 0; layer--) {
            for (int i = 0; i < layerSizes[layer]; i++) {
                double error = 0;
                for (int j = 0; j < layerSizes[layer + 1]; j++) {
                    error += deltas[layer + 1][j] * weights[layer][i][j];
                }
                deltas[layer][i] = error * reluDeriv(zValues[layer][i]);
            }
        }
        for (int layer = 0; layer < weights.length; layer++) {
            for (int i = 0; i < layerSizes[layer]; i++) {
                for (int j = 0; j < layerSizes[layer + 1]; j++) {
                    double gradient = deltas[layer + 1][j] * activations[layer][i];
                    weightVelocities[layer][i][j] = momentum * weightVelocities[layer][i][j]
                            - learningRate * gradient;
                    weights[layer][i][j] += weightVelocities[layer][i][j];
                }
            }
            for (int j = 0; j < layerSizes[layer + 1]; j++) {
                biasVelocities[layer][j] = momentum * biasVelocities[layer][j]
                        - learningRate * deltas[layer + 1][j];
                biases[layer][j] += biasVelocities[layer][j];
            }
        }
    }
    public int predict(double[] input) {
        double[] output = forward(input);
        int maxIdx = 0;
        double maxVal = output[0];
        for (int i = 1; i < output.length; i++) {
            if (output[i] > maxVal) {
                maxVal = output[i];
                maxIdx = i;
            }
        }
        return maxIdx;
    }
    public double calculateAccuracy() {
        double[][] inputs = new double[100][2];
        double[][] targets = new double[100][3];
        int idx = 0;
        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < 10; j++) {
                double x1 = i / 9.0;
                double x2 = j / 9.0;
                inputs[idx][0] = x1;
                inputs[idx][1] = x2;

                double diff = Math.abs(x1 - x2);
                double margin = 0.1;  // Equal band
                if (diff < margin) {
                    //Equal
                    targets[idx] = new double[]{0, 1, 0};  // [G, E, L]
                } else if (x1 > x2) {
                    // Greater
                    targets[idx] = new double[]{1, 0, 0};
                } else {
                    // Less
                    targets[idx] = new double[]{0, 0, 1};
                }
                idx++;
            }
        }
        double[][] testCases = {
                {0.00, 0.00},
                {0.00, 0.50},
                {0.50, 0.00},
                {0.30, 0.30},
                {0.70, 0.30},
                {0.20, 0.80},
                {0.90, 0.10},
                {0.45, 0.50},
                {0.60, 0.40},
                {0.10, 0.90}
        };
        String[] labels = {"Greater", "Equal", "Less"};
        System.out.println("\n=== Testing ===");
        int correct = 0;
        for (int i = 0; i < testCases.length; i++) {
            double x1 = testCases[i][0];
            double x2 = testCases[i][1];
            double[] output = forward(new double[]{x1, x2});
            int prediction = predict(new double[]{x1, x2});
            double diff = Math.abs(x1 - x2);
            int expected = 0;
            if (diff < 0.1) {
                expected = 1;  // Equal
            } else if (x1 > x2) {
                expected = 0;  // Greater
            } else {
                expected = 2;  // Less
            }
            boolean isCorrect = prediction == expected;
            if (isCorrect) {
                correct++;
            }
            String status = isCorrect ? "yes" : "no";
            System.out.printf("Input: [%.2f, %.2f] → Pred: %s (Expected: %s) %s [%.3f, %.3f, %.3f]%n",
                    x1, x2,
                    labels[prediction], labels[expected], status,
                    output[0], output[1], output[2]);
        }
        for (int i = 0; i < inputs.length; i++) {
            int prediction = predict(inputs[i]);
            int expected = 0;
            if (targets[i][1] == 1.0) expected = 1;
            if (targets[i][2] == 1.0) expected = 2;
            if (prediction == expected) correct++;
        }
        double accuracy = correct / 100.0;
        System.out.printf("\nOverall Accuracy: %d/100 = %.1f%%\n", correct, correct / 1.0);
        return accuracy;
    }
    public void trainDataset(double[][] inputs, double[][] targets, int epochs) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0;

            for (int i = 0; i < inputs.length; i++) {
                // Forward pass
                double[] output = forward(inputs[i]);

                // Calculate loss (cross-entropy) BEFORE backprop
                for (int j = 0; j < output.length; j++) {
                    if (targets[i][j] == 1.0) {
                        totalLoss -= Math.log(Math.max(output[j], 1e-10));
                    }
                }
                backward(targets[i]);
            }
            if (epoch % 100 == 0) {
                System.out.printf("Epoch %d - Loss: %.4f%n", epoch, totalLoss / inputs.length);
            }
        }
    }
    public String classify(double x1, double x2) {
        double[] out = forward(new double[]{x1, x2});
        double g = out[0];
        double e = out[1];
        double l = out[2];

        int idx = 0;
        double max = g;
        if (e > max) {
            max = e;
            idx = 1;
        }
        if (l > max) {
            max = l;
            idx = 2;
        }

        if (idx == 0) return String.format("GREATER (x1 > x2) [%.1f%% confident]", g * 100);
        else if (idx == 1) return String.format("EQUAL (x1 = x2) [%.1f%% confident]", e * 100);
        else return String.format("LESS (x1 < x2) [%.1f%% confident]", l * 100);
    }
    public double scale(double value, double maxRange)
    {
        return Math.max(0, Math.min(1, value / maxRange));
    }
    }