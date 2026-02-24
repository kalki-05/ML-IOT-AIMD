#!/usr/bin/env python3

import sys
import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

def load_model(model_name):
    """Load the saved model."""
    try:
        model = joblib.load(f'/home/kalki/all-3.34/main/scratch/{model_name}.pkl')
        return model
    except FileNotFoundError:
        print(f"Error: Model file {model_name}.pkl not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading {model_name}.pkl: {e}")
        sys.exit(1)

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
    features.fillna(features.mean(), inplace=True)
    poly_features = features[['rtt', 'bytes_sent', 'bytes_acked', 'delivered', 
                              'bytes_sent_to_acked', 'delivered_to_sent']]
    X_poly = poly.transform(poly_features)
    X_log = np.log1p(features[['rtt', 'bytes_sent', 'bytes_acked', 'delivered', 
                               'bytes_sent_to_acked', 'delivered_to_sent']].clip(lower=0))
    X_combined = np.concatenate([X_poly, X_log], axis=1)
    X_combined = np.concatenate([X_combined, features[['bytes_sent_to_acked', 'delivered_to_sent']].values], axis=1)
    if scaler:
        X_combined = scaler.transform(X_combined)
    return X_combined

def preprocess_features_throughput_latency(rtt, bytes_sent, bytes_acked, delivered, scaler=None):
    """Preprocess the input features for the throughput and latency models."""
    features = np.array([[rtt, bytes_sent, bytes_acked, delivered]])
    if scaler:
        features = scaler.transform(features)
    return features

def main(rtt, bytes_sent, bytes_acked, delivered):
    # Load models
    packet_loss_model = load_model('packet_loss_model')
    throughput_model = load_model('throughput_model')
    latency_model = load_model('latency_model')

    # Load the polynomial transformer and the appropriate scalers
    poly = load_model('poly_transformer')
    scaler_packet_loss = load_model('scaler_packet_loss')
    scaler_throughput_latency = load_model('scaler_throughput_latency')

    # Preprocess input features for each model
    X_packet_loss = preprocess_features_packet_loss(rtt, bytes_sent, bytes_acked, delivered, poly, scaler_packet_loss)
    X_throughput_latency = preprocess_features_throughput_latency(rtt, bytes_sent, bytes_acked, delivered, scaler_throughput_latency)

    # Make predictions
    try:
        packet_loss_pred = float(packet_loss_model.predict(X_packet_loss)[0])
        throughput_pred = float(throughput_model.predict(X_throughput_latency)[0])
        latency_pred = float(latency_model.predict(X_throughput_latency)[0])
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)

    # Output predictions
    print(f"{packet_loss_pred} {throughput_pred} {latency_pred}")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python3 predict.py <rtt> <bytes_sent> <bytes_acked> <delivered>")
        sys.exit(1)

    # Parse input arguments
    try:
        rtt = float(sys.argv[1])
        bytes_sent = float(sys.argv[2])
        bytes_acked = float(sys.argv[3])
        delivered = float(sys.argv[4])
    except ValueError:
        print("Error: All inputs must be numeric values.")
        sys.exit(1)

    # Run main prediction function
    main(rtt, bytes_sent, bytes_acked, delivered)

    print(f"Input data - rtt: {rtt}, bytes_sent: {bytes_sent}, bytes_acked: {bytes_acked}, delivered: {delivered}")
