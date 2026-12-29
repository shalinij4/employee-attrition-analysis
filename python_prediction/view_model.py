
import joblib

# Load the saved model
model = joblib.load("attrition_model.pkl")

# Display model information
print("Model loaded successfully!")
print("\nModel type:")
print(type(model))

print("\nModel details:")
print(model)

print("\nModel parameters:")
print(model.get_params())
