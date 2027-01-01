import tiktoken
import numpy as np

file_path = "D:/Fuzzy_Text_Generation/Sample_Text.txt"  ## Set Path of Sample Text Data and Encode the Text Using Tiktoken (needs to be pre-installed). # Please set your file path accordingly in your localhost. ##
#Combined_Text from following URLs using <|endoftext|> Token
#url = "https://www.gutenberg.org/ebooks/1952.txt.utf-8"
#url = "https://www.gutenberg.org/ebooks/7256.txt.utf-8"
 

with open(file_path, "r", encoding="utf-8") as file:
     text_data = file.read()
tokenizer = tiktoken.get_encoding("gpt2")
encoded = tokenizer.encode(text_data, allowed_special={"<|endoftext|>"})
total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data, allowed_special={"<|endoftext|>"}))
##============================================

def configure_gaussian_curves(             ##Generation of the 8-Gaussian Curves over the range 0 to 50256  
    x_min, x_max, num_curves=8, overlap_height=0.69, margin_ratio=0.20
):
  total_range = x_max - x_min
  margin = total_range * margin_ratio
  first_mean = x_min + margin
  last_mean = x_max - margin
  means = np.linspace(first_mean, last_mean, num_curves)
  delta_mu = (last_mean - first_mean) / (num_curves - 1)
  sigma = delta_mu / (2.0 * np.sqrt(-2.0 * np.log(overlap_height)))
  return means, sigma

X_MIN, X_MAX = 0, 50256
NUM_CURVES = 8
OVERLAP_HEIGHT = 0.85
MARGIN_RATIO = 0.1

means, sigma = configure_gaussian_curves(
    X_MIN, X_MAX, NUM_CURVES, OVERLAP_HEIGHT, MARGIN_RATIO
)
##============================================

def normalized_gaussian(x, mu, sigma):         ## Function to generate individual Token-embedding values (8) over the 8 Fuzzy-sets for every input-Tokens (x) ## 
  return np.exp(-0.5 * ((x - mu) / sigma) ** 2)
##============================================

def scaled_sigmoid(x, k=0.012, x0=512.5):  ## Function to generate Positional-embeddings scaled over sigmoid-curve for positional-value x (1024 values) ## 
    """
    Computes a sigmoid curve scaled over x in.
    Parameters:
    - x: Input value or NumPy array (1 to 1024)
    - k: Steepness of the curve (default 0.012)
    - x0: Midpoint where y = 0.5 (default 512.5)

    """
    y = 1 / (1 + np.exp(-k * (x - x0)))
    return y
x_vals = np.arange(1, 1025)
y_standard = scaled_sigmoid(x_vals)
##============================================

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))   ## Sigmoid function to be used later to train weight-values against sample_text tokens 
# ==========================================

def build_gaussian_matrix(x_integers, means, sigma):    ## Function to generate matrix of Token-embedding values over the 8 Fuzzy-sets for sequence of input-Tokens (x_integers) ##
  """
    Computes the normalized Gaussian values for an array of consecutive integers
    across all curves using NumPy broadcasting.
    Returns a 2D matrix of shape (len(x_integers), len(means)).

    """
  x_col = np.asarray(x_integers, dtype=float)[:, None]  # Say Shape: (100, 1)
  mu_row = np.asarray(means, dtype=float)[None, :]  # Shape: (1, 8)
  return np.exp(-0.5 * ((x_col - mu_row) / sigma) ** 2) # Shape: (100, 8)
# ==========================================

x_integers = encoded  ## Generate Gaussian matrix of input-tokens from Sample_Text.txt file. Set chunk-size of 1023 tokens for each sequence later to be used in loop ## 
enc = np.array(encoded)
enc = enc.reshape(total_tokens, 1)
gaussian_matrix = build_gaussian_matrix(x_integers, means, sigma)
rows, cols = gaussian_matrix.shape
chunk_size = 1023
rows_B_g = []
# ==========================================

for start_idx in range(0, rows, chunk_size):      ## Outer loop: sequentially grabs chunks of 1023 rows
    end_idx = min(start_idx + chunk_size, rows)
    current_block = gaussian_matrix[start_idx:end_idx]  
    enc_b = enc[start_idx:end_idx]
    rows_b, cols_b = current_block.shape
    rows_g = rows_b -2
    cols_g = cols_b
    B_g = np.zeros((rows_g, cols_g), dtype=current_block.dtype)
    S_g = np.zeros((8, 8), dtype=current_block.dtype) #An extra row is taken. Rows can be total 7 also.
    K_g = np.zeros((8, 1), dtype=current_block.dtype) #An extra row is taken. Rows can be total 7 also.
    
##=======================================
    for i in range(rows_g):     # The actual beginning of weight-generation and training-loop against Tokens from Sample_Text.txt
        for j in range(0,7):   # To consider operation of last Token with up to 7 preceding Tokens
            if i - j >= 0:
               S_g[j, :] = np.mean(np.outer(current_block[i - j, :], current_block[i + 1, :]), axis=0, keepdims=True) 
               K_g[j, :] = (y_standard[i - j + 1] * y_standard[i - j + 2]) / y_standard[i - j + 3]

        
        B_g[i, :] = np.max(S_g, axis=0, keepdims=True)
        K_non_zero_vals = K_g[K_g != 0]
        K = np.mean(K_non_zero_vals) if K_non_zero_vals.size > 0 else 0.0
        S_g = np.zeros((8, 8), dtype=current_block.dtype) #Reset values to zeros
        K_g = np.zeros((8, 1), dtype=current_block.dtype) #Reset values to zeros
##===================================================================

        np.random.seed(123)   ## Generating weights and training of weights 
        W_scaled = (np.random.randn(1, 8) * np.sqrt(1.0 / 8)) * K
        base_lr = 0.05
        learning_rate = base_lr * (K ** 2) 
        epochs = 10000
        for epoch in range(epochs + 1):
            # Forward pass: Apply the constant scaling factor 'K'
            W_effective = sigmoid(W_scaled / K)
            y_pred = (W_effective * B_g[i, :]) 
            # 3. Backward pass: Chain rule includes sigmoid derivative W_effective * (1 - W_effective)
            error = y_pred - current_block[i + 2, :]
            d_loss_d_Weff = (2 / (B_g[i, :]).size) * (error * B_g[i, :])
            d_Weff_d_Wscaled = W_effective * (1.0 - W_effective) * (1.0 / K)
            dW_scaled = d_loss_d_Weff * d_Weff_d_Wscaled
            W_scaled -= learning_rate * dW_scaled
            W_scaled = W_scaled.flatten()
            y_pred = y_pred.flatten()

        row_B_g = np.hstack((enc_b[i, :], enc_b[i + 1, :], enc_b[i + 2, :], i + 1 , i + 2, i + 3, K, W_scaled))
        rows_B_g.append(row_B_g)
    enc_B_g = np.vstack(rows_B_g)    
enc_B_g_F = np.vstack(enc_B_g) 
np.save("D:/Fuzzy_Text_Generation/token_and_weight_array.npy", enc_B_g_F)  ## Save Token-information and generated weights in an .npy file format. # Please set your file path accordingly in your localhost.

print(enc_B_g_F.shape)
print(enc_B_g_F)