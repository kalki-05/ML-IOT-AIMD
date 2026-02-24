import socket
import joblib
import numpy as np
import pandas as pd
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_model(model_name):
    """Load the saved model."""
    try:
        model = joblib.load(f'{model_name}.pkl')
        return model
    except FileNotFoundError:
        logging.error(f"Model file {model_name}.pkl not found.")
        return None
    except Exception as e:
        logging.error(f"Error loading {model_name}.pkl: {e}")
        return None

def preprocess_features_packet_loss(rtt, bytes_sent, bytes_acked, delivered, poly, scaler=None):
    """Preprocess the input features for the packet loss model."""
    features = pd.DataFrame({
        'rtt': [rtt],
        'bytes_sent': [bytes_sent],
        'bytes_acked': [bytes_acked],
        'delivered': [delivered],
        'bytes_sent_to_acked': [bytes_sent / bytes_acked if bytes_acked != 0 else np.nan],
        'delivered_to_sent': [delivered / bytes_sent if bytes_sent != 0 else np.nan]
    })

    # Fill missing values
    features.fillna(features.mean(), inplace=True)

    # Apply Polynomial Features
    poly_features = features[['rtt', 'bytes_sent', 'bytes_acked', 'delivered', 
                              'bytes_sent_to_acked', 'delivered_to_sent']]
    X_poly = poly.transform(poly_features)

    # Log-transform certain features
    X_log = np.log1p(features[['rtt', 'bytes_sent', 'bytes_acked', 'delivered', 
                               'bytes_sent_to_acked', 'delivered_to_sent']].clip(lower=0))

    # Concatenate polynomial and log features
    X_combined = np.concatenate([X_poly, X_log], axis=1)

    # Convert to a DataFrame and ensure column names are strings
    X_combined_df = pd.DataFrame(X_combined)
    X_combined_df.columns = X_combined_df.columns.astype(str)

    # Ensure that both 'bytes_sent_to_acked' and 'delivered_to_sent' are present
    features = pd.concat([X_combined_df, features[['bytes_sent_to_acked', 'delivered_to_sent']]], axis=1)

    if scaler:
        # Scale the features
        X_combined_scaled = scaler.transform(features)

    return X_combined_scaled

def preprocess_features_throughput_latency(rtt, bytes_sent, bytes_acked, delivered, scaler=None):
    """Preprocess the input features for the throughput and latency models."""
    features = pd.DataFrame({
        'rtt': [rtt],
        'bytes_sent': [bytes_sent],
        'bytes_acked': [bytes_acked],
        'delivered': [delivered]
    })

    # Ensure column names are consistent strings
    features.columns = features.columns.astype(str)

    if scaler:
        # Scale the features
        features_scaled = scaler.transform(features)

    return features_scaled


def predict(features_packet_loss, features_throughput_latency, packet_loss_model, throughput_model, latency_model):
    """Make predictions using the loaded models."""
    try:
        packet_loss_pred = float(packet_loss_model.predict(features_packet_loss)[0])
        throughput_pred = float(throughput_model.predict(features_throughput_latency)[0])
        latency_pred = float(latency_model.predict(features_throughput_latency)[0])
        return packet_loss_pred, throughput_pred, latency_pred
    except Exception as e:
        logging.error(f"Error during prediction: {e}")
        return None

# Load the models and preprocessors
packet_loss_model = load_model('packet_loss_model')
throughput_model = load_model('throughput_model')
latency_model = load_model('latency_model')
poly = load_model('poly_transformer')
scaler_packet_loss = load_model('scaler_packet_loss')
scaler_throughput_latency = load_model('scaler_throughput_latency')

if not all([packet_loss_model, throughput_model, latency_model, poly, scaler_packet_loss, scaler_throughput_latency]):
    logging.error("Failed to load all models or preprocessors. Server is shutting down.")
    exit(1)

# Set up the server
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind(('localhost', 9000))
server_socket.listen(5)

logging.info("Prediction server is running on port 9000...")

while True:
    client_socket, addr = server_socket.accept()
    data = client_socket.recv(1024).decode('utf-8')
    
    if data:
        try:
            # Parse and preprocess the input data
            features = list(map(float, data.split(',')))
            rtt, bytes_sent, bytes_acked, delivered = features

            # Preprocess features for packet loss
            X_packet_loss = preprocess_features_packet_loss(rtt, bytes_sent, bytes_acked, delivered, poly, scaler_packet_loss)
            
            # Preprocess features for throughput and latency
            X_throughput_latency = preprocess_features_throughput_latency(rtt, bytes_sent, bytes_acked, delivered, scaler_throughput_latency)

            # Make predictions
            predictions = predict(X_packet_loss, X_throughput_latency, packet_loss_model, throughput_model, latency_model)
            
            if predictions:
                packet_loss, throughput, latency = predictions
                logging.info(f"Predictions: Packet Loss: {packet_loss}, Throughput: {throughput}, Latency: {latency}")
                response = f"{packet_loss} {throughput} {latency}"
            else:
                response = "Error during prediction"
            
            # Send response back to the client
            client_socket.send(response.encode('utf-8'))

        except Exception as e:
            logging.error(f"Error processing request: {e}")
            client_socket.send("Error during prediction".encode('utf-8'))
     
    client_socket.close()
    
    
    // Code assistance generated by ChatGPT. Source: OpenAI (2024). Available at: https://chat.openai.com
