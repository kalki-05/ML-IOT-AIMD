#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <numeric>
#include <cstdlib> // For popen and pclose
#include "ns3/random-variable-stream.h"
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/packet-sink.h"
#include "ns3/error-model.h"

#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>

#include <thread>  // For std::this_thread
#include <chrono>  // For std::chrono

using namespace ns3;
using namespace std;

NS_LOG_COMPONENT_DEFINE("IoT_AIMD");

// Structure to store each row from the dataset, holding network metrics
struct DatasetRow {
    double cwnd;          // Congestion window
    double ssthresh;      // Slow start threshold
    double bytes_retrans; // Retransmitted bytes
    uint32_t bytes_sent;  // Total bytes sent
    uint32_t bytes_acked; // Total bytes acknowledged
};

// Function to check if a string can be converted to a double
bool IsValidNumber(const string& str) {
    try {
        stod(str);  // Try converting the string to a double
    } catch (invalid_argument& e) {
        return false;  // Return false if the conversion fails
    }
    return true;
}

// Function to load the dataset from a CSV file, ignoring the header row
vector<DatasetRow> LoadDataset(const string& filename) {
    ifstream file(filename);
    string line;
    vector<DatasetRow> dataset;

    bool isFirstRow = true;  // Used to skip the header row

    // Read each row from the CSV file
    while (getline(file, line)) {
        // Skip the first row (header)
        if (isFirstRow) {
            isFirstRow = false;
            continue;
        }

        stringstream ss(line);
        DatasetRow row;
        string value;

        // Parse cwnd (congestion window)
        getline(ss, value, ';');
        if (IsValidNumber(value)) {
            row.cwnd = stod(value);
        } else {
            cerr << "Invalid cwnd value: " << value << ". Skipping this row." << endl;
            continue;  // Skip this row if cwnd is invalid
        }

        // Parse ssthresh (slow start threshold)
        getline(ss, value, ';');
        if (IsValidNumber(value)) {
            row.ssthresh = stod(value);
        } else {
            cerr << "Invalid ssthresh value: " << value << ". Skipping this row." << endl;
            continue;  // Skip this row if ssthresh is invalid
        }

        // Parse bytes_retrans (retransmitted bytes)
        getline(ss, value, ';');
        if (IsValidNumber(value)) {
            row.bytes_retrans = stod(value);
        } else {
            cerr << "Invalid bytes_retrans value: " << value << ". Skipping this row." << endl;
            continue;  // Skip this row if bytes_retrans is invalid
        }

        // Parse bytes_sent (total bytes sent)
        getline(ss, value, ';');
        row.bytes_sent = stoul(value);

        // Parse bytes_acked (total bytes acknowledged)
        getline(ss, value, ';');
        row.bytes_acked = stoul(value);

        // Add the row to the dataset
        dataset.push_back(row);
    }

    file.close();  // Close the file when done
    return dataset;
}

// Class to simulate the AIMD (Additive Increase, Multiplicative Decrease) application
class AIMDApplication : public Application {
public:
    AIMDApplication();
    virtual ~AIMDApplication();

    void Setup(Ptr<Socket> socket, Address address, uint32_t packetSize, DataRate initialRate);
    void SendPacket(std::vector<DatasetRow>& dataset, size_t step);
    void PrintMetrics();

private:
    virtual void StartApplication(void);
    virtual void StopApplication(void);

    // Function to get predictions from the machine learning model
    double GetMLPrediction(double rtt, double bytes_sent, double bytes_acked, double delivered, double &throughput_pred, double &latency_pred);

    Ptr<Socket> m_socket;   // Socket for sending data
    Address m_peer;         // Peer address
    uint32_t m_packetSize;  // Size of each packet
    DataRate m_dataRate;    // Initial data rate
    EventId m_sendEvent;    // Event handler for sending packets
    bool m_running;         // Application running status
    uint32_t m_packetsSent; // Number of packets sent
    double m_sendingRate;   // Current sending rate

    // Variables to track performance metrics
    double totalBytesSent = 0;
    double totalBytesAcked = 0;
    double totalPacketsLost = 0;
    double totalPacketsSent = 0;
    vector<double> latencies;  // Latency measurements
};

AIMDApplication::AIMDApplication() 
    : m_socket(0), m_peer(), m_packetSize(0), m_dataRate(0), m_sendEvent(),
      m_running(false), m_packetsSent(0), m_sendingRate(2.0) // Initial sending rate
{}

AIMDApplication::~AIMDApplication() {
    m_socket = 0;
}

// Function to print the final metrics after simulation
void AIMDApplication::PrintMetrics() {
    std::cout << "Total Packets Sent: " << totalPacketsSent << std::endl;
    std::cout << "Total Packets Acknowledged: " << totalBytesAcked << std::endl;
}

// Function to call the Python server and retrieve machine learning predictions
double AIMDApplication::GetMLPrediction(double rtt, double bytes_sent, double bytes_acked, double delivered, 
                                        double &throughput_pred, double &latency_pred) {
    int sock = 0;
    struct sockaddr_in serv_addr;
    char buffer[1024] = {0};

    // Setting up the server address (localhost)
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_port = htons(9000);  // Use port 9000 for the connection

    // Convert the server address from text to binary format
    if (inet_pton(AF_INET, "127.0.0.1", &serv_addr.sin_addr) <= 0) {
        std::cerr << "Invalid address/Address not supported\n";
        return -1.0;
    }

    // Retry the connection in case of failure
    int max_retries = 5;
    int retry_count = 0;
    while (retry_count < max_retries) {
        sock = socket(AF_INET, SOCK_STREAM, 0);
        if (sock < 0) {
            std::cerr << "Socket creation error\n";
            retry_count++;
            std::this_thread::sleep_for(std::chrono::seconds(1)); // Wait 1 second before retrying
            continue;
        }

        // Attempt to connect to the server
        if (connect(sock, (struct sockaddr *)&serv_addr, sizeof(serv_addr)) < 0) {
            std::cerr << "Connection Failed\n";
            close(sock);
            retry_count++;
            std::this_thread::sleep_for(std::chrono::seconds(1)); // Wait 1 second before retrying
            continue;
        }
        break; // Connection successful, break the loop
    }

    if (retry_count == max_retries) {
        std::cerr << "Max retries reached. Unable to connect to the server.\n";
        return -1.0;
    }

    // Send data to the prediction server
    std::string data = std::to_string(rtt) + "," + std::to_string(bytes_sent) + "," +
                       std::to_string(bytes_acked) + "," + std::to_string(delivered);
    send(sock, data.c_str(), data.length(), 0);

    // Receive the server's response
    int valread = read(sock, buffer, 1024);
    close(sock);

    if (valread > 0) {
        std::string response(buffer);
        std::stringstream ss(response);
        double packet_loss_pred;

        // Parse the predicted packet loss, throughput, and latency
        ss >> packet_loss_pred >> throughput_pred >> latency_pred;

        std::cout << "[DEBUG] Predicted packet loss: " << packet_loss_pred 
                  << "%, Predicted throughput: " << throughput_pred 
                  << " Mbps, Predicted latency: " << latency_pred << " ms\n";

        return packet_loss_pred; // Return the predicted packet loss
    } else {
        std::cerr << "Error: Could not parse the output from the prediction server.\n";
        return -1.0;
    }
}

// Function to set up the AIMD application with its socket, peer address, packet size, and initial rate
void AIMDApplication::Setup(Ptr<Socket> socket, Address address, uint32_t packetSize, DataRate initialRate) {
    m_socket = socket;
    m_peer = address;
    m_packetSize = packetSize;
    m_dataRate = initialRate;
}

// Function to start the AIMD application, binding the socket and connecting to the peer
void AIMDApplication::StartApplication(void) {
    m_running = true;
    m_socket->Bind();     // Bind the socket to an address
    m_socket->Connect(m_peer);  // Connect the socket to the peer
}

// Function to stop the AIMD application, cancel any pending events, and close the socket
void AIMDApplication::StopApplication(void) {
    m_running = false;

    if (m_sendEvent.IsRunning()) {
        Simulator::Cancel(m_sendEvent);  // Cancel any scheduled events
    }

    if (m_socket) {
        m_socket->Close();  // Close the socket connection
    }
}

// Function to send packets and adjust congestion window based on ML predictions
void AIMDApplication::SendPacket(std::vector<DatasetRow>& dataset, size_t step) {
    if (step >= dataset.size()) {
        std::cout << "End of dataset reached." << std::endl;
        return;
    }

    DatasetRow row = dataset[step];
    double rtt = 100.0; // Placeholder RTT value
    double bytes_sent = row.bytes_sent;
    double bytes_acked = row.bytes_acked;
    double delivered = row.bytes_acked; // Assuming delivered packets equal to acknowledged

    double throughput_pred = 0.0;
    double latency_pred = 0.0;
    double predicted_packet_loss = GetMLPrediction(rtt, bytes_sent, bytes_acked, delivered, throughput_pred, latency_pred);

    totalPacketsSent++;

    // Debugging output for ML predictions
    std::cout << "[DEBUG] Predicted packet loss: " << predicted_packet_loss 
              << "%, Predicted throughput: " << throughput_pred 
              << " Mbps, Predicted latency: " << latency_pred 
              << " ms. Current cwnd: " << row.cwnd << std::endl;

    // Adjust the congestion window based on predicted packet loss
    bool congestion_detected = false;
    static int grace_period = 0; // Introduce a grace period for cwnd adjustment
    if (predicted_packet_loss < 1.0 || grace_period > 0) {
        row.cwnd += 1.0 / row.cwnd;  // Increase cwnd (AIMD behavior)
        grace_period = std::max(0, grace_period - 1);  // Decrease the grace period
        std::cout << "[ML Integration] Packet sent at cwnd: " << row.cwnd << std::endl;
    } else {
        row.cwnd = std::max(row.cwnd * 0.9, 1.0);  // Decrease cwnd by 10%
        congestion_detected = true;
        grace_period = 20;  // Set a grace period of 20 packets
        std::cout << "[ML Integration] Congestion detected. Reducing cwnd by 10% to: " << row.cwnd << std::endl;
    }

    // Simulate random network latency
    Ptr<UniformRandomVariable> uv = CreateObject<UniformRandomVariable>();
    uv->SetAttribute("Min", DoubleValue(100));
    uv->SetAttribute("Max", DoubleValue(200));
    double current_latency = uv->GetValue();
    latencies.push_back(current_latency);

    // Track total bytes sent
    totalBytesSent += row.bytes_sent;

    // Only track acknowledged bytes if no congestion is detected
    if (!congestion_detected) {
        totalBytesAcked += row.bytes_acked;
        std::cout << "[DEBUG] Packet acknowledged: " << row.bytes_acked << " bytes. Total acknowledged: " << totalBytesAcked << std::endl;
    } else {
        std::cout << "[DEBUG] Congestion detected, no acknowledgment for this packet." << std::endl;
    }

    // Accumulate metrics every 200 packets for reporting
    static double total_packet_loss = 0.0;
    static double total_throughput = 0.0;
    static double total_latency = 0.0;
    static int packet_count = 0;

    total_packet_loss += predicted_packet_loss;
    total_throughput += throughput_pred;
    total_latency += current_latency;
    packet_count++;

    // Calculate jitter
    static double total_jitter = 0.0;
    if (latencies.size() > 1) {
        double jitter = abs(latencies.back() - latencies[latencies.size() - 2]);
        total_jitter += jitter;
    }

    // Output the metrics after every 200 packets
    if (packet_count == 200) {
        double average_packet_loss = total_packet_loss / 200.0;
        double average_throughput = total_throughput / 200.0;
        double average_latency = total_latency / 200.0;
        double average_jitter = (latencies.size() > 1) ? total_jitter / (latencies.size() - 1) : 0.0;

        std::cout << "---------------- Metrics After " << totalPacketsSent << " Packets [ML Integration] ----------------" << std::endl;
        std::cout << "Throughput: " << average_throughput << " Mbps" << std::endl;
        std::cout << "Packet Loss: " << average_packet_loss << "%" << std::endl;
        std::cout << "Average Latency: " << average_latency << " ms" << std::endl;
        std::cout << "Jitter: " << average_jitter << " ms" << std::endl;
        std::cout << "----------------------------------------------------" << std::endl;

        // Reset metrics
        total_packet_loss = total_throughput = total_latency = total_jitter = 0.0;
        packet_count = 0;
    }

    // Schedule the next packet transmission
    if (++step < dataset.size()) {
        m_sendEvent = Simulator::Schedule(Seconds(0.1 / row.cwnd), &AIMDApplication::SendPacket, this, dataset, step);
    } else {
        std::cout << "[DEBUG] End of dataset, all packets sent." << std::endl;
    }
}

int main(int argc, char* argv[]) {
    LogComponentEnable("IoT_AIMD", LOG_LEVEL_ALL);
    std::cout << "Starting IoT AIMD simulation..." << std::endl;

    // Load the dataset from the specified file
    string dataset_file = "/iot/lenient_cleaned_reno1_log.csv"; 
    vector<DatasetRow> dataset = LoadDataset(dataset_file);
    std::cout << "Dataset loaded with " << dataset.size() << " rows." << std::endl;

    if (dataset.empty()) {
        std::cerr << "Error: Loaded dataset is empty!" << std::endl;
        return 1;
    }

    // Create two nodes for the simulation
    NodeContainer nodes;
    nodes.Create(2);

    // Set up a point-to-point connection between the nodes with limited bandwidth and higher delay
    PointToPointHelper pointToPoint;
    pointToPoint.SetDeviceAttribute("DataRate", StringValue("20Mbps"));
    pointToPoint.SetChannelAttribute("Delay", StringValue("50ms"));

    NetDeviceContainer devices = pointToPoint.Install(nodes);

    // Set up an error model to simulate packet loss
    Ptr<RateErrorModel> em = CreateObject<RateErrorModel>();
    em->SetAttribute("ErrorRate", DoubleValue(0.002));
    devices.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(em));

    // Install the internet stack on the nodes and assign IP addresses
    InternetStackHelper stack;
    stack.Install(nodes);

    Ipv4AddressHelper address;
    address.SetBase("10.1.1.0", "255.255.255.0");
    Ipv4InterfaceContainer interfaces = address.Assign(devices);

    // Set up a packet sink to receive data at the destination node
    uint16_t port = 8080;
    Address sinkAddress(InetSocketAddress(interfaces.GetAddress(1), port));
    PacketSinkHelper packetSinkHelper("ns3::TcpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
    ApplicationContainer sinkApps = packetSinkHelper.Install(nodes.Get(1));
    sinkApps.Start(Seconds(0.0));
    sinkApps.Stop(Seconds(10.0));

    // Set up the AIMD application on the source node (node 0)
    Ptr<Socket> sourceSocket = Socket::CreateSocket(nodes.Get(0), TcpSocketFactory::GetTypeId());
    Ptr<AIMDApplication> app = CreateObject<AIMDApplication>();
    app->Setup(sourceSocket, sinkAddress, 1024, DataRate("1Mbps"));
    nodes.Get(0)->AddApplication(app);
    app->SetStartTime(Seconds(1.0));
    app->SetStopTime(Seconds(120.0));

    // Start sending packets using the AIMD application and dataset
    app->SendPacket(dataset, 0);

    Simulator::Run();  // Start the simulation
    Simulator::Destroy();  // Clean up the simulation

    app->PrintMetrics();  // Output final metrics after the simulation
    std::cout << "Simulation finished." << std::endl;
    return 0;
}


// Code assistance generated by ChatGPT. Source: OpenAI (2024). Available at: https://chat.openai.com
