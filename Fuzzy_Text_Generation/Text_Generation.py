import tiktoken
import numpy as np


##===============================
def configure_gaussian_curves(     ##Generation of the 8-Gaussian Curves over the range 0 to 50256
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
##===============================
## Variables to be used later during mapping of generated gaussian-values in fuzzy-sets to corresponding Token values on x-axis, during new text-generation ##

MIN_SIGNIFICANT_Y = 1e-7 # To be used later during text-generation. Changing the value to bigger numbers, say 1e-4, creates more meaningful discrete words at times. However, it may happen at times, without decreasing it to lower numbers like 1e-10 or less, no texts at all will be generated.
TOLERANCE = .9  # Max allowed element-wise difference (to be used later)
x_candidates = np.linspace(X_MIN, X_MAX, 50257)  
Y_candidates = np.exp(
    -0.5 * ((x_candidates[:, None] - means[None, :]) / sigma) ** 2
)
##==============================================

## Function to generate individual Token-embedding values (8) over the 8 Fuzzy-sets for every input-Tokens (x) ## 
def normalized_gaussian(x, mu, sigma):
  return np.exp(-0.5 * ((x - mu) / sigma) ** 2)
##==============================================

## Function to generate Positional-embeddings scaled over sigmoid-curve for positional-value x (1024 values) ##
def scaled_sigmoid(x, k=0.012, x0=512.5):  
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
# ==============================================================

## Loading the pre-trained weights; initiating the starting-text following which new Tokens or texts will be generated; initiating the tokenizer ‘Tiktoken’ with ‘gpt2’ encoding and encoding the ‘starting-text’ ##
weight_arr = np.load("D:/Fuzzy_Text_Generation/token_and_weight_array.npy") # Please set your file path accordingly in your localhost
starting_data = "This is the way"  # Initiating starting-text. Needs to be at least 2 words/Token for now to generate text.
tokenizer = tiktoken.get_encoding("gpt2")
encoded = tokenizer.encode(starting_data)
##=====================================================

#Initiating new Token or text generation loop 
for i in range(50):  
    second_last_val = encoded[-2]  
    last_val = encoded[-1]         
    x = len(encoded)

# 1. Check for exact order match: 
    exact_matches = np.where((weight_arr[:, 0] == second_last_val) & (weight_arr[:, 1] == last_val))[0]

# 2. Check for reverse order match: 
    reverse_matches = np.where((weight_arr[:, 0] == last_val) & (weight_arr[:, 1] == second_last_val))[0]

    if len(exact_matches) > 0:   # Check if an exact match is found
        selected_row_idx = exact_matches[0]
        W_scaled = weight_arr[selected_row_idx, 7:]
        K = weight_arr[selected_row_idx, 6]
        B_g = np.zeros((x, 8), dtype=float)
        S_g = np.zeros((8, 8), dtype=float) #An extra row is taken. Rows can be total 7 also.
        K_g = np.zeros((8, 1), dtype=float) #An extra row is taken. Rows can be total 7 also.
        
        for j in range(x):
            for l in range(1,8):
                if j - l >= 0:                    
                   
                   S_g[l-1, :] = np.mean(np.outer(np.array([normalized_gaussian(encoded[j - l], mu, sigma) for mu in means]), np.array([normalized_gaussian(encoded[j], mu, sigma) for mu in means])), axis=0, keepdims=True)
                   K_g[l-1, :] = (y_standard[j - l + 1] * y_standard[j + 1]) / y_standard[j + 2]
        B_g[j, :] = np.max(S_g, axis=0, keepdims=True)
        N_NEW_non_zero_vals = K_g[K_g != 0]
        N_NEW = np.mean(N_NEW_non_zero_vals) if N_NEW_non_zero_vals.size > 0 else 0.0
        Y_NEW = ((W_scaled * (N_NEW/K)) * (B_g[j, :]))
        Y_NEW = Y_NEW.flatten()
        print(Y_NEW)

        active_mask = Y_NEW >= MIN_SIGNIFICANT_Y 
        active_mask = active_mask.flatten()
        max_diff_active = np.max(      # Element-wise max difference only across active curves
        np.abs(Y_candidates[:, active_mask] - Y_NEW[active_mask]), axis=1)
        matching_decimal_x = x_candidates[max_diff_active <= TOLERANCE]
        rounded_integers = np.unique(np.rint(matching_decimal_x).astype(int))  # Convert matching decimal x-values to unique nearest integers 
        
        # Re-evaluate Y-values at these exact integer x-values to verify tolerance
        Y_integers = np.exp(
        -0.5 * ((rounded_integers[:, None] - means[None, :]) / sigma) ** 2)
        integer_max_diffs = np.max(
        np.abs(Y_integers[:, active_mask] - Y_NEW[active_mask]), axis=1)

        # Keep only the integers that strictly stay within TOLERANCE after rounding
        valid_int_mask = integer_max_diffs <= TOLERANCE
        final_matching_integers = rounded_integers[valid_int_mask]
        final_Y_integers = Y_integers[valid_int_mask]
        final_diffs = integer_max_diffs[valid_int_mask]

        if len(final_matching_integers) > 0:
            sort_idx = np.argsort(final_diffs)    # Sort from closest match to farthest match
            ordered_matching_x = final_matching_integers[sort_idx]
            total_matching_x = len(ordered_matching_x)
            best_order_val = ordered_matching_x[:1]
            encoded = np.append(encoded, best_order_val)
            
        else:       #Iteratively keep on deleting column from Y_NEW with minimum values 
            while Y_NEW.size > 1:   
                  min_Y_idx = np.argmin(Y_NEW)
                  Y_NEW = np.delete(Y_NEW, min_Y_idx)
                  active_mask = Y_NEW >= MIN_SIGNIFICANT_Y
                  active_mask = active_mask.flatten()

                  
                  max_diff_active = np.max(   # Element-wise max difference ONLY across active curves
                  np.abs(Y_candidates[:, active_mask] - Y_NEW[active_mask]), axis=1)
                  matching_decimal_x = x_candidates[max_diff_active <= TOLERANCE]
                  rounded_integers = np.unique(np.rint(matching_decimal_x).astype(int))  # Convert matching decimal x-values to unique nearest integers 
                          
                  # Re-evaluate Y-values at these exact integer x-values to verify tolerance
                  Y_integers = np.exp(
                  -0.5 * ((rounded_integers[:, None] - means[None, :]) / sigma) ** 2)
                  integer_max_diffs = np.max(
                  np.abs(Y_integers[:, active_mask] - Y_NEW[active_mask]), axis=1)
                  
                  # Keep only the integers that strictly stay within TOLERANCE after rounding
                  valid_int_mask = integer_max_diffs <= TOLERANCE
                  final_matching_integers = rounded_integers[valid_int_mask]
                  final_Y_integers = Y_integers[valid_int_mask]
                  final_diffs = integer_max_diffs[valid_int_mask]
                  if len(final_matching_integers) > 0:
                     sort_idx = np.argsort(final_diffs)  # Sort from closest match to farthest match
                     ordered_matching_x = final_matching_integers[sort_idx]
                     total_matching_x = len(ordered_matching_x)
                     best_order_val = ordered_matching_x[:1]
                     encoded = np.append(encoded, best_order_val)
                     break

        

        

    elif len(reverse_matches) > 0:  # Check if a reverse match is found

        selected_row_idx = reverse_matches[0]
        W_scaled = weight_arr[selected_row_idx, 7:]
        K = weight_arr[selected_row_idx, 6]
        B_g = np.zeros((x, 8), dtype=float)
        S_g = np.zeros((8, 8), dtype=float)
        K_g = np.zeros((8, 1), dtype=float)
        for j in range(x):
            for l in range(1,8):
                if j - l >= 0: 
                   S_g[l-1, :] = np.mean(np.outer(np.array([normalized_gaussian(encoded[j - l], mu, sigma) for mu in means]), np.array([normalized_gaussian(encoded[j], mu, sigma) for mu in means])), axis=0, keepdims=True)
                   K_g[l-1, :] = (y_standard[j - l + 1] * y_standard[j + 1]) / y_standard[j + 2]
        B_g[j, :] = np.max(S_g, axis=0, keepdims=True)
        N_NEW_non_zero_vals = K_g[K_g != 0]
        N_NEW = np.mean(N_NEW_non_zero_vals) if N_NEW_non_zero_vals.size > 0 else 0.0
        Y_NEW = ((W_scaled * (N_NEW/K)) * (B_g[j, :]))
        Y_NEW = Y_NEW.flatten()
        print(Y_NEW)


        active_mask = Y_NEW >= MIN_SIGNIFICANT_Y
        active_mask = active_mask.flatten()
        max_diff_active = np.max(     # Element-wise max difference ONLY across active curves
        np.abs(Y_candidates[:, active_mask] - Y_NEW[active_mask]), axis=1)
        matching_decimal_x = x_candidates[max_diff_active <= TOLERANCE]
        rounded_integers = np.unique(np.rint(matching_decimal_x).astype(int)) # Convert matching decimal x-values to unique nearest integers


        # Re-evaluate Y-values at these exact integer x-values to verify tolerance
        Y_integers = np.exp(
        -0.5 * ((rounded_integers[:, None] - means[None, :]) / sigma) ** 2)
        integer_max_diffs = np.max(
        np.abs(Y_integers[:, active_mask] - Y_NEW[active_mask]), axis=1)
        
        # Keep only the integers that strictly stay within TOLERANCE after rounding
        valid_int_mask = integer_max_diffs <= TOLERANCE
        final_matching_integers = rounded_integers[valid_int_mask]
        final_Y_integers = Y_integers[valid_int_mask]
        final_diffs = integer_max_diffs[valid_int_mask]
        if len(final_matching_integers) > 0:
            sort_idx = np.argsort(final_diffs)   # Sort from closest match to farthest match
            ordered_matching_x = final_matching_integers[sort_idx]
            total_matching_x = len(ordered_matching_x)
            best_order_val = ordered_matching_x[:1]
            encoded = np.append(encoded, best_order_val)

        else:   #Iteratively keep on deleting column from Y_NEW with minimum values 
            while Y_NEW.size > 1:
                  min_Y_idx = np.argmin(Y_NEW)
                  Y_NEW = np.delete(Y_NEW, min_Y_idx)
                  active_mask = Y_NEW >= MIN_SIGNIFICANT_Y
                  active_mask = active_mask.flatten()

                    
                  max_diff_active = np.max(   # Element-wise max difference ONLY across active curves
                  np.abs(Y_candidates[:, active_mask] - Y_NEW[active_mask]), axis=1)
                  matching_decimal_x = x_candidates[max_diff_active <= TOLERANCE]
                  rounded_integers = np.unique(np.rint(matching_decimal_x).astype(int)) # Convert matching decimal x-values to unique nearest integers

                                      
                  # Re-evaluate Y-values at these exact integer x-values to verify tolerance
                  Y_integers = np.exp(
                 -0.5 * ((rounded_integers[:, None] - means[None, :]) / sigma) ** 2)
                  integer_max_diffs = np.max(
                  np.abs(Y_integers[:, active_mask] - Y_NEW[active_mask]), axis=1)
                              
                  # Keep only the integers that strictly stay within TOLERANCE after rounding
                  valid_int_mask = integer_max_diffs <= TOLERANCE
                  final_matching_integers = rounded_integers[valid_int_mask]
                  final_Y_integers = Y_integers[valid_int_mask]
                  final_diffs = integer_max_diffs[valid_int_mask]
                  if len(final_matching_integers) > 0:
                     sort_idx = np.argsort(final_diffs)  # Sort from closest match to farthest match
                     ordered_matching_x = final_matching_integers[sort_idx]
                     total_matching_x = len(ordered_matching_x)
                     best_order_val = ordered_matching_x[:1]
                     encoded = np.append(encoded, best_order_val)
                     break
            
        
  

        
    else:   # When no matches are found (exact or reverse)

        B_g = np.zeros((x, 8), dtype=float)
        S_g = np.zeros((8, 8), dtype=float)
        K_g = np.zeros((8, 1), dtype=float)
        for j in range(x):
            for l in range(1,8):
                if j - l >= 0: 
                   S_g[l-1, :] = np.mean(np.outer(np.array([normalized_gaussian(encoded[j - l], mu, sigma) for mu in means]), np.array([normalized_gaussian(encoded[j], mu, sigma) for mu in means])), axis=0, keepdims=True)
                   K_g[l-1, :] = (y_standard[j - l + 1] * y_standard[j + 1]) / y_standard[j + 2]
        B_g[j, :] = np.max(S_g, axis=0, keepdims=True)
        N_NEW_non_zero_vals = K_g[K_g != 0]
        N_NEW = np.mean(N_NEW_non_zero_vals) if N_NEW_non_zero_vals.size > 0 else 0.0
        Y_NEW = B_g[j, :] * (N_NEW)
        Y_NEW = Y_NEW.flatten()
        print(Y_NEW)

        
        active_mask = Y_NEW >= MIN_SIGNIFICANT_Y
        active_mask = active_mask.flatten()
        max_diff_active = np.max(   # Element-wise max difference ONLY across active curves
        np.abs(Y_candidates[:, active_mask] - Y_NEW[active_mask]), axis=1)
        matching_decimal_x = x_candidates[max_diff_active <= TOLERANCE]
        rounded_integers = np.unique(np.rint(matching_decimal_x).astype(int))  # Convert matching decimal x-values to unique nearest integers
        
        # Re-evaluate Y-values at these exact integer x-values to verify tolerance
        Y_integers = np.exp(
        -0.5 * ((rounded_integers[:, None] - means[None, :]) / sigma) ** 2)
        integer_max_diffs = np.max(
        np.abs(Y_integers[:, active_mask] - Y_NEW[active_mask]), axis=1)
                
        # Keep only the integers that strictly stay within TOLERANCE after rounding
        valid_int_mask = integer_max_diffs <= TOLERANCE
        final_matching_integers = rounded_integers[valid_int_mask]
        final_Y_integers = Y_integers[valid_int_mask]
        final_diffs = integer_max_diffs[valid_int_mask]

        if len(final_matching_integers) > 0:
            sort_idx = np.argsort(final_diffs)   # Sort from closest match to farthest match
            ordered_matching_x = final_matching_integers[sort_idx]
            total_matching_x = len(ordered_matching_x)
            best_order_val = ordered_matching_x[:1]                
            encoded = np.append(encoded, best_order_val)

        else:   #Iteratively keep on deleting column from Y_NEW with minimum values 
            while Y_NEW.size > 1:
                  min_Y_idx = np.argmin(Y_NEW)
                  Y_NEW = np.delete(Y_NEW, min_Y_idx)
                  active_mask = Y_NEW >= MIN_SIGNIFICANT_Y
                  active_mask = active_mask.flatten()

                
                  max_diff_active = np.max(   # Element-wise max difference ONLY across active curves
                  np.abs(Y_candidates[:, active_mask] - Y_NEW[active_mask]), axis=1)
                  matching_decimal_x = x_candidates[max_diff_active <= TOLERANCE]
                  rounded_integers = np.unique(np.rint(matching_decimal_x).astype(int)) # Convert matching decimal x-values to unique nearest integers
                                                  
                  # Re-evaluate Y-values at these exact integer x-values to verify tolerance
                  Y_integers = np.exp(
                  -0.5 * ((rounded_integers[:, None] - means[None, :]) / sigma) ** 2)
                  integer_max_diffs = np.max(
                  np.abs(Y_integers[:, active_mask] - Y_NEW[active_mask]), axis=1)
                                          
                  # Keep only the integers that strictly stay within TOLERANCE after rounding
                  valid_int_mask = integer_max_diffs <= TOLERANCE
                  final_matching_integers = rounded_integers[valid_int_mask]
                  final_Y_integers = Y_integers[valid_int_mask]
                  final_diffs = integer_max_diffs[valid_int_mask]
                  if len(final_matching_integers) > 0:                         
                     sort_idx = np.argsort(final_diffs) # Sort from closest match to farthest match
                     ordered_matching_x = final_matching_integers[sort_idx]
                     total_matching_x = len(ordered_matching_x)
                     best_order_val = ordered_matching_x[:1]
                     encoded = np.append(encoded, best_order_val)
                     break

        

int_arr = encoded.astype(int)
decoded_text = tokenizer.decode(int_arr.tolist()) 
print(int_arr)  
print(decoded_text)



