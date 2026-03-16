import os 
import json
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# ----------------------------------------
# Configuration
SAVE_DIR = "GAN_output"
GEN_DIR = os.path.join(SAVE_DIR, "gen")
LOSS_DIR = os.path.join(SAVE_DIR, "loss")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(GEN_DIR, exist_ok=True)
os.makedirs(LOSS_DIR, exist_ok=True)

LEAKY_RELU_ALPHA = 0.2
LEARNING_RATE = 2e-4
NUM_EPOCHS = 250000
BATCH_SIZE = 256
NOISE_DIM = 100
HIDDEN_DIM = 28
G_OUTPUT_DIM = 28 * 28
D_OUTPUT_DIM = 1 

# ---- PROCESS EXISTING MODEL_WEIGHTS
# Initialize Weights
D_W1 = None
D_b1 = None
D_W2 = None
D_b2 = None
D_W3 = None
D_b3 = None

G_W1 = None
G_b1 = None
G_W2 = None
G_b2 = None
G_W3 = None
G_b3 = None

# filename = 'model_weights.json'
# try:
#     with open(filename, 'r') as file:
#         data_dict = json.load(file)
#     print("Data loaded successfully into a dictionary:")

#     # Last saved Discriminator Params
#     D_W1 = np.array(data_dict['D']['hl1']['W'])
#     D_b1 = np.array(data_dict['D']['hl1']['b'])
#     D_W2 = np.array(data_dict['D']['hl2']['W'])
#     D_b2 = np.array(data_dict['D']['hl2']['b'])
#     D_W3 = np.array(data_dict['D']['hl3']['W'])
#     D_b3 = np.array(data_dict['D']['hl3']['b'])

#     # Last saved Generator Params
#     G_W1 = np.array(data_dict['G']['hl1']['W'])
#     G_b1 = np.array(data_dict['G']['hl1']['b'])
#     G_W2 = np.array(data_dict['G']['hl2']['W'])
#     G_b2 = np.array(data_dict['G']['hl2']['b'])
#     G_W3 = np.array(data_dict['G']['hl3']['W'])
#     G_b3 = np.array(data_dict['G']['hl3']['b'])

# except FileNotFoundError:
#     print(f"Error: The file '{filename}' was not found.")
    
# except json.JSONDecodeError:
#     print(f"Error: Could not decode JSON from the file '{filename}'. Check if the file content is valid JSON.")

# ----------------------------------------
# Define Support Functions 
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

def sigmoid_derivative(x):
    # s'(x) = s(x) * (1 - s(x)))
    return x * (1.0 - x)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - x**2

def leaky_relu(x, alpha=LEAKY_RELU_ALPHA):
    # if x > 0: then leaky_relu(x) = x.
    # if x <= 0: then leaky_relu(x) = alpha*x  
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=LEAKY_RELU_ALPHA):
    # if x > 0: then 1.0
    # if x <= 0: then alpha
    return np.where(x > 0, 1.0, alpha)

def binary_cross_entropy(y_pred, y_true, eps=1e-8):
    # BCE is used in GANs because it is designed for binary classification tasks
    # In this case, determining if the discriminator's prediction matches the ground truth
    # (real image vs fake image)
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def binary_cross_entropy_derivative(y_pred, y_true, eps = 1e-8):
    dx = -(y_true / np.clip(y_pred, eps, 1.0)) + ((1 - y_true) / np.clip(1 - y_pred, eps, 1.0))
    return dx

# ----------------------------------------
# Create Classes for Neural Network Layers
class Dense_Layer:
    def __init__(self, input_dim, output_dim, W = None, b = None):
        # He-style scaling works reasonably well with leaky ReLU
        if W is None:
            self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        else:
            self.W = W 
        if b is None:
            self.b = np.zeros((1, output_dim))
        else:
            self.b = b 

        # Initialize Caches
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        return np.dot(x, self.W) + self.b

    def backward(self, gradient_output):
        # grad_output shape: (batch, out_dim)
        batch_size = self.x.shape[0]

        self.dW = np.dot(self.x.T, gradient_output) / batch_size
        self.db = np.sum(gradient_output, axis=0, keepdims=True) / batch_size
        gradient_input = np.dot(gradient_output, self.W.T)
        return gradient_input

    def step(self, lr = LEARNING_RATE):
        self.W -= lr * self.dW
        self.b -= lr * self.db

# ----------------------------------------
# Create Generator
class Generator():
    # Structure of the Generator will be as follows:
    # Input -> Hidden Layer 1 -> Hidden Layer 2 -> Output
    def __init__(self, noise_dim = NOISE_DIM, hidden_dim = HIDDEN_DIM, output_dim = G_OUTPUT_DIM):
        self.hl1 = Dense_Layer(noise_dim, hidden_dim, W=G_W1, b=G_b1)
        self.hl2 = Dense_Layer(hidden_dim, hidden_dim, W=G_W2, b=G_b2)
        self.hl3 = Dense_Layer(hidden_dim, output_dim, W=G_W3, b=G_b3)

        # Initialize Caches 
        # HL1
        self.z1 = None
        self.a1 = None 
        # HL2
        self.z2 = None
        self.a2 = None
        # Output
        self.output = None

    def forward_propagation(self, z):
        # Input -> HL1 
        self.z1 = self.hl1.forward(z)
        self.a1 = leaky_relu(self.z1)

        # HL1 -> HL2
        self.z2 = self.hl2.forward(self.a1)
        self.a2 = leaky_relu(self.z2)

        # HL2 -> Output
        self.output = self.hl3.forward(self.a2)
        # self.output = sigmoid(self.output)
        self.output = tanh(self.output)
        return self.output
    
    def backwards_propagation(self, gradient_output):
        
        # gradient = gradient_output * sigmoid_derivative(self.output)
        gradient = gradient_output * tanh_derivative(self.output)
        gradient = self.hl3.backward(gradient)

        gradient = gradient * leaky_relu_derivative(self.z2)
        gradient = self.hl2.backward(gradient)

        gradient = gradient * leaky_relu_derivative(self.z1)
        gradient = self.hl1.backward(gradient)

        return gradient 

    def learning_step(self, lr = LEARNING_RATE):
        # Update params in each of the Layers based on backwards prop result
        self.hl1.step(lr)
        self.hl2.step(lr)
        self.hl3.step(lr)
        
# ----------------------------------------
# Create Discriminator
class Discriminator():
    # Structure of the Generator will be as follows:
    # Input -> Hidden Layer 1 -> Hidden Layer 2 -> Output
    def __init__(self, input_dim = 1, hidden_dim = HIDDEN_DIM, output_dim = D_OUTPUT_DIM):
        self.hl1 = Dense_Layer(input_dim, hidden_dim, W=D_W1, b=D_b1)
        self.hl2 = Dense_Layer(hidden_dim, hidden_dim, W=D_W2, b=D_b2)
        self.hl3 = Dense_Layer(hidden_dim, output_dim, W=D_W3, b=D_b3)

        # Initialize Caches 
        # HL1
        self.z1 = None
        self.a1 = None 
        # HL2
        self.z2 = None
        self.a2 = None
        # Output
        self.logits = None
        self.output = None

    def forward_propagation(self, z):
        # Input -> HL1 
        self.z1 = self.hl1.forward(z)
        self.a1 = leaky_relu(self.z1)

        # HL1 -> HL2
        self.z2 = self.hl2.forward(self.a1)
        self.a2 = leaky_relu(self.z2)

        # HL2 -> Output
        self.logits = self.hl3.forward(self.a2)
        self.output = sigmoid(self.logits)
        # self.output = self.logits
        return self.output
    
    def backwards_propagation(self, gradient_output):
        
        gradient = gradient_output * sigmoid_derivative(self.output)
        # gradient = gradient_output* self.output
        gradient = self.hl3.backward(gradient)

        gradient = gradient * leaky_relu_derivative(self.z2)
        gradient = self.hl2.backward(gradient)

        gradient = gradient * leaky_relu_derivative(self.z1)
        gradient = self.hl1.backward(gradient)

        return gradient 

    def learning_step(self, lr = LEARNING_RATE):
        # Update params in each of the Layers based on backwards prop result
        self.hl1.step(lr)
        self.hl2.step(lr)
        self.hl3.step(lr)

# ----------------------------------------
# Execution

# ----------------------------------------
# Load & Prepare Dataset
df = pd.read_csv('./data/MNIST.csv')

# Transform to a NumPy Array
labeled_data = np.array(df)
m,n = labeled_data.shape 
print('Dataset has the following shape:', m,n)

# Shuffle Dataset -- Ensure we create a shuffle generator object for reproducibility.
seed_value = 322
rng = np.random.default_rng(seed_value)
rng.shuffle(labeled_data)

# Note that the MNIST dataset has a label (indicating the number as the first column).
data = labeled_data.T # data is now n,m
labels = data[0]
data = data[1:n]
# data = data / 255. # Normalize to [0,1]
data = ((data/255.) * 2) - 1 # Normalize to [-1, 1]

# Visualize some of the dataset
idx = np.random.randint(m)
data_sample = data[:,idx].reshape(28,28)
plt.imshow(data_sample, cmap='gray')
plt.title(f'Sample MNIST image of a {labels[idx]}')
# plt.show()

# Sample Dataset
# ----------------------------------------
def sample_dataset(dataset, num_samples = BATCH_SIZE):
    num_cols = dataset.shape[1]
    sample_idx = np.random.choice(num_cols, size=num_samples, replace = True)
    sample_data = dataset[:, sample_idx]
    return sample_data

def sample_noise(batch_size = BATCH_SIZE, noise_dim = NOISE_DIM):
    return np.random.randn(batch_size, noise_dim)

# ----------------------------------------
# Training Configurations

noise_dim = NOISE_DIM
hidden_dim = HIDDEN_DIM*HIDDEN_DIM
g_output_dim = G_OUTPUT_DIM
d_output_dim = D_OUTPUT_DIM

# input_dim = BATCH_SIZE
batch_size = BATCH_SIZE
epochs = NUM_EPOCHS

# input_dim = 1
# batch_size = 1
# epochs = 50000

lr_g = LEARNING_RATE
lr_d = LEARNING_RATE

G = Generator(noise_dim=noise_dim, hidden_dim=hidden_dim, output_dim=g_output_dim)
D = Discriminator(input_dim=g_output_dim, hidden_dim=hidden_dim, output_dim=d_output_dim)

d_losses = []
g_losses = []

# Create a fixed noise vector for sample generation
fixed_noise = sample_noise(batch_size=16, noise_dim=noise_dim)

# ----------------------------------------
# Training Cycle 
for epoch in range(epochs):
    # ------------------------------------
    # Train Discriminator 
    x_real = sample_dataset(dataset = data, num_samples = batch_size)
    y_real = np.ones((batch_size, 1))

    z = sample_noise(batch_size=batch_size, noise_dim = noise_dim)
    x_fake = G.forward_propagation(z)
    y_fake = np.zeros((batch_size, 1))

    # Obtain Discriminator Predictions 
    # Pass through real data 
    d_real = D.forward_propagation(x_real.T)
    loss_real = binary_cross_entropy(d_real, y_real)

    gradient_d_real = binary_cross_entropy_derivative(d_real, y_real)
    D.backwards_propagation(gradient_d_real)    

    # Store gradients from real pass
    real_gradients = {
        "hl1_dW": D.hl1.dW.copy(), "hl1_db": D.hl1.db.copy(),
        "hl2_dW": D.hl2.dW.copy(), "hl2_db": D.hl2.db.copy(),
        "hl3_dW": D.hl3.dW.copy(), "hl3_db": D.hl3.db.copy(),
    }

    # Pass through fake data
    d_fake = D.forward_propagation(x_fake)
    loss_fake = binary_cross_entropy(d_fake, y_fake)

    gradient_d_fake = binary_cross_entropy_derivative(d_fake, y_fake)
    D.backwards_propagation(gradient_d_fake)    

    # Store gradients from fake pass
    fake_gradients = {
        "hl1_dW": D.hl1.dW.copy(), "hl1_db": D.hl1.db.copy(),
        "hl2_dW": D.hl2.dW.copy(), "hl2_db": D.hl2.db.copy(),
        "hl3_dW": D.hl3.dW.copy(), "hl3_db": D.hl3.db.copy(),
    }

    # Average Real and Fake gradients to update the Discriminator.
    # This allows it to learn to adapt to both dataset. 
    D.hl1.dW = 0.5 * (real_gradients["hl1_dW"] + fake_gradients["hl1_dW"])
    D.hl1.db = 0.5 * (real_gradients["hl1_db"] + fake_gradients["hl1_db"])
    D.hl2.dW = 0.5 * (real_gradients["hl2_dW"] + fake_gradients["hl2_dW"])
    D.hl2.db = 0.5 * (real_gradients["hl2_db"] + fake_gradients["hl2_db"])
    D.hl3.dW = 0.5 * (real_gradients["hl3_dW"] + fake_gradients["hl3_dW"])
    D.hl3.db = 0.5 * (real_gradients["hl3_db"] + fake_gradients["hl3_db"])

    D.learning_step(lr_d)
    d_loss = 0.5 * (loss_real + loss_fake)

    # ------------------------------------
    # Train Generator
    z = sample_noise(batch_size=batch_size, noise_dim = noise_dim)
    x_fake = G.forward_propagation(z)

    # Generator wants D(fake) -> 1
    d_generator_pred = D.forward_propagation(x_fake)
    y_gen = np.ones((batch_size, 1))
    g_loss = binary_cross_entropy(d_generator_pred, y_gen)

    # gradient of generator loss wrt discriminator output
    gradient_g_discriminator_output = binary_cross_entropy_derivative(y_true = y_gen, y_pred = d_generator_pred)
    # Backprop through D, but do not step D
    gradient_fake_x = D.backwards_propagation(gradient_g_discriminator_output)

    # Backprop into G
    G.backwards_propagation(gradient_fake_x)
    G.learning_step(lr_g)

    d_losses.append(d_loss)
    g_losses.append(g_loss)

    if epoch % 50 == 0:
        print(f"Epoch {epoch:4d} | D loss: {d_loss:.4f} | G loss: {g_loss:.4f}")

        # Generate Samples to save as we train
        if epoch % 250 == 0:

            # Save parameters 
            parameters = {
                'D':{
                    'hl1':{'W':D.hl1.W.tolist(), 'b':D.hl1.b.tolist()},
                    'hl2':{'W':D.hl2.W.tolist(), 'b':D.hl2.b.tolist()},
                    'hl3':{'W':D.hl3.W.tolist(), 'b':D.hl3.b.tolist()},
                    'losses':d_losses,
                    },
                'G':{
                    'hl1':{'W':G.hl1.W.tolist(), 'b':G.hl1.b.tolist()},
                    'hl2':{'W':G.hl2.W.tolist(), 'b':G.hl2.b.tolist()},
                    'hl3':{'W':G.hl3.W.tolist(), 'b':G.hl3.b.tolist()},
                    'losses':g_losses,
                    }
            }
            
            
            # Define the filename
            filename = 'model_weights.json'
            # Save the dictionary to a JSON file
            try:
                with open(filename, 'w') as json_file:
                    json.dump(parameters, json_file, indent=4) # indent for pretty printing
                print(f"Successfully saved nested dictionary to {filename}")
            except IOError as e:
                print(f"Error writing to file: {e}")

            # z = sample_noise(batch_size=batch_size, noise_dim = noise_dim)
            sample_gen = G.forward_propagation(fixed_noise)

            fig, axes = plt.subplots(4, 4, figsize=(6, 6))
            for i, ax in enumerate(axes.flat):
                img = sample_gen[i].reshape(28, 28)
                img = (img + 1) / 2 # re-normalize to [0,1] instead of [-1,1]
                ax.imshow(img, cmap="gray")
                ax.axis("off")
        
            plt.tight_layout()
            plt.savefig(f"{SAVE_DIR}/gen/epoch_{epoch}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

            # Save Losses
            plt.figure()
            plt.plot(d_losses, label="Discriminator")
            plt.plot(g_losses, label="Generator")
            plt.legend()
            plt.savefig(f"{SAVE_DIR}/loss/loss_epoch_{epoch}.png")
            plt.close()
