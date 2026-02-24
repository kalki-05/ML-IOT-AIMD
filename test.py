import socket

def test_server_connection():
    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect(('127.0.0.1', 9000))
        print("Successfully connected to the server on port 9000.")
        client_socket.close()
    except Exception as e:
        print(f"Failed to connect to the server: {e}")

test_server_connection()
