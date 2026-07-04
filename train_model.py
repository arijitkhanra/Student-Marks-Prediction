import csv
import pickle

def train_and_save_model():
    print("Loading dataset...")
    
    x_vals = []
    y_vals = []
    
    with open('dataset.csv', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            x_vals.append(float(row['Hours']))
            y_vals.append(float(row['Marks']))
            
    # Calculate means
    n = len(x_vals)
    mean_x = sum(x_vals) / n
    mean_y = sum(y_vals) / n
    
    # Calculate slope (m) and intercept (c) for y = mx + c
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_vals, y_vals))
    denominator = sum((x - mean_x) ** 2 for x in x_vals)
    
    m = numerator / denominator
    c = mean_y - m * mean_x
    
    print(f"Model trained! Slope: {m:.2f}, Intercept: {c:.2f}")
    
    # Save the model
    model = {'m': m, 'c': c}
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    print("Model saved to model.pkl successfully.")

if __name__ == "__main__":
    train_and_save_model()
