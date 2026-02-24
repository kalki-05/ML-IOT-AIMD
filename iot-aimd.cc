#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <numeric> // For accumulate function
#include "ns3/random-variable-stream.h"
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"
#include "ns3/packet-sink.h"
#include "ns3/error-model.h"

using namespace ns3;
using namespace std;

NS_LOG_COMPONENT_DEFINE ("IoT_AIMD");

// This structure represents each row in the dataset, holding relevant network metrics.
struct DatasetRow {
    double cwnd;
    double ssthresh;
    double bytes_retrans;
    uint32_t bytes_sent;
    uint32_t bytes_acked;
};

// Helper function to check if a string can be converted into a valid number.
bool IsValidNumber(const string& str) {
    try {
        stod(str);
    } catch (invalid_argument& e) {
        return false;  // Not a valid number
    }
    return true;
}

// Function to load the dataset from a CSV file into memory, skipping the header row.
vector<DatasetRow> LoadDataset(const string& filename) {
    ifstream file(filename);
    string line;
    vector<DatasetRow> dataset;

    bool isFirstRow = true;  // Skip the first row (header).

    // Read each line from the CSV file.
    while (getline(file, line)) {
        if (isFirstRow) {  // Skip the first line (header).
            isFirstRow = false;
            continue;
        }

        stringstream ss(line);
        DatasetRow row;
        string value;

        // Parse cwnd (congestion window).
        getline(ss, value, ';');
        if (IsValidNumber(value)) {
            row.cwnd = stod(value);
        } else {
            cerr << "Invalid cwnd value: " << value << ". Skipping this row." << endl;
            continue;  // Skip the row if cwnd is invalid.
        }

        // Parse ssthresh (slow start threshold).
        getline(ss, value, ';');
        if (IsValidNumber(value)) {
            row.ssthresh = stod(value);
        } else {
            cerr << "Invalid ssthresh value: " << value << ". Skipping this row." << endl;
            continue;  // Skip the row if ssthresh is invalid.
        }

        // Parse bytes_retrans (retransmitted bytes).
        getline(ss, value, ';');
        if (IsValidNumber(value)) {
            row.bytes_retrans = stod(value);
        } else {
            cerr << "Invalid bytes_retrans value: " << value << ". Skipping this row." << endl;
            continue;  // Skip the row if bytes_retrans is invalid.
        }

        // Parse bytes_sent (total bytes sent).
        getline(ss, value, ';');
        row.bytes_sent = stoul(value);

        // Parse bytes_acked (bytes successfully acknowledged).
        getline(ss, value, ';');
        row.bytes_acked = stoul(value);

        dataset.push_back(row);  // Add the row to the dataset.
    }

    file.close();
    return dataset;
}

class AIMDApplication : public Application
{
public:
  AIMDApplication ();
  virtual ~AIMDApplication();

  void Setup (Ptr<Socket> socket, Address address, uint32_t packetSize, DataRate initialRate);
  void SendPacket (vector<DatasetRow>& dataset, size_t step);
  void PrintMetrics();
  
private:
  virtual void StartApplication (void);
  virtual void StopApplication (void);

  void AdjustRate (bool success);

  Ptr<Socket>     m_socket;
  Address         m_peer;
  uint32_t        m_packetSize;
  DataRate        m_dataRate;
  EventId         m_sendEvent;
  bool            m_running;
  uint32_t        m_packetsSent;
  double          m_sendingRate;
  uint32_t        m_congestionThreshold; // Used to simulate a congestion threshold.

  // Variables to track various performance metrics.
  double totalBytesSent = 0;
  double totalBytesAcked = 0;
  double totalPacketsLost = 0;
  double totalPacketsSent = 0;
  vector<double> latencies;
};

AIMDApplication::AIMDApplication ()
  : m_socket (0),
    m_peer (),
    m_packetSize (0),
    m_dataRate (0),
    m_sendEvent (),
    m_running (false),
    m_packetsSent (0),
    m_sendingRate (2.0), // Initial packet sending rate.
    m_congestionThreshold (10) // Trigger congestion after 10 packets to simulate conditions.
{
}

AIMDApplication::~AIMDApplication()
{
  m_socket = 0;
}

// Function to print the overall metrics after the simulation.
void AIMDApplication::PrintMetrics() {
    std::cout << "Total Packets Sent: " << totalPacketsSent << std::endl;
    std::cout << "Total Packets Acknowledged: " << totalBytesAcked << std::endl;
}

void
AIMDApplication::Setup (Ptr<Socket> socket, Address address, uint32_t packetSize, DataRate initialRate)
{
  m_socket = socket;
  m_peer = address;
  m_packetSize = packetSize;
  m_dataRate = initialRate;
}

void
AIMDApplication::StartApplication (void)
{
  m_running = true;
  m_socket->Bind();  // Bind the socket to an address.
  m_socket->Connect (m_peer);  // Connect the socket to the peer address.
}

void
AIMDApplication::StopApplication (void)
{
  m_running = false;

  if (m_sendEvent.IsRunning ())  // Cancel any scheduled events if the application is stopped.
    {
      Simulator::Cancel (m_sendEvent);
    }

  if (m_socket)
    {
      m_socket->Close ();  // Close the socket connection.
    }
}

// This function handles sending packets based on the dataset and tracks performance metrics.
void AIMDApplication::SendPacket(vector<DatasetRow>& dataset, size_t step) {
    if (step >= dataset.size()) {
        std::cout << "End of dataset reached." << std::endl;
        return;
    }

    DatasetRow row = dataset[step];
    double cwnd = row.cwnd;

    totalPacketsSent++;

    // Simulate random packet loss.
    Ptr<UniformRandomVariable> randomLoss = CreateObject<UniformRandomVariable>();
    randomLoss->SetAttribute("Min", DoubleValue(0.0));
    randomLoss->SetAttribute("Max", DoubleValue(1.0));
    bool isPacketLost = randomLoss->GetValue() < 0.05;  // 5% chance of packet loss.

    if (isPacketLost) {
        totalPacketsLost++;
        cwnd = std::max(cwnd * 0.92, 1.0);  // Reduce cwnd by 10% in case of congestion.
        std::cout << "Congestion detected. Reducing cwnd by 10% to: " << cwnd << std::endl;
    } else {
        cwnd += 1.0 / cwnd;  // Apply AIMD increase if no packet loss.
        std::cout << "Packet sent at cwnd: " << cwnd << std::endl;
    }

    // Simulate random latency using a uniform distribution.
    Ptr<UniformRandomVariable> uv = CreateObject<UniformRandomVariable>();
    uv->SetAttribute("Min", DoubleValue(100));
    uv->SetAttribute("Max", DoubleValue(200));
    latencies.push_back(uv->GetValue());

    // Track total bytes sent and acknowledged.
    totalBytesSent += row.bytes_sent;
    if (!isPacketLost) {
        totalBytesAcked += row.bytes_acked;  // Only count if the packet wasn't lost.
    }

    // Every 10 packets, print performance metrics.
    if (step % 10 == 0 && step > 0) {
        double throughputMbps = (totalBytesAcked * 8.0) / (10 * 1e6);  // Calculate throughput in Mbps.
        double packetLossPercent = (totalPacketsLost / totalPacketsSent) * 100;

        double averageLatency = accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();
        double jitter = 0.0;
        for (size_t i = 1; i < latencies.size(); ++i) {
            jitter += abs(latencies[i] - latencies[i - 1]);
        }
        jitter /= (latencies.size() - 1);

        std::cout << "---------------- Metrics After " << step << " Packets ----------------" << std::endl;
        std::cout << "Throughput: " << throughputMbps << " Mbps" << std::endl;
        std::cout << "Packet Loss: " << packetLossPercent << "%" << std::endl;
        std::cout << "Average Latency: " << averageLatency << " ms" << std::endl;
        std::cout << "Jitter: " << jitter << " ms" << std::endl;
        std::cout << "----------------------------------------------------" << std::endl;
    }

    // Schedule the next packet transmission.
    if (++step < dataset.size()) {
        m_sendEvent = Simulator::Schedule(Seconds(0.1 / cwnd), &AIMDApplication::SendPacket, this, dataset, step);
    }
}

int 
main (int argc, char *argv[])
{
  LogComponentEnable ("IoT_AIMD", LOG_LEVEL_ALL);

  std::cout << "Starting IoT AIMD simulation..." << std::endl;
  // Load the dataset from the provided file.
  string dataset_file = "/iot/lenient_cleaned_reno1_log.csv"; // Update this path to your dataset location.
  vector<DatasetRow> dataset = LoadDataset(dataset_file);
  
  std::cout << "Dataset loaded with " << dataset.size() << " rows." << std::endl;
  
  if (dataset.empty()) {
  std::cerr << "Error: The loaded dataset is empty!" << std::endl;
  return 1;
  }

  NodeContainer nodes;
  nodes.Create (2);  // Create two nodes for the simulation.

  // Set up a point-to-point connection with limited bandwidth and increased delay.
  PointToPointHelper pointToPoint;
  pointToPoint.SetDeviceAttribute ("DataRate", StringValue ("20Mbps"));  // Lower bandwidth to trigger congestion sooner.
  pointToPoint.SetChannelAttribute ("Delay", StringValue ("50ms"));     // Increase delay to simulate latency.

  // Install the point-to-point devices on the nodes.
  NetDeviceContainer devices = pointToPoint.Install (nodes);

  // Optionally, set up a packet loss model (this adds error on the receiver).
  Ptr<RateErrorModel> em = CreateObject<RateErrorModel> ();
  em->SetAttribute ("ErrorRate", DoubleValue (0.002));  // Simulate 0.2% packet loss.
  devices.Get (1)->SetAttribute ("ReceiveErrorModel", PointerValue (em));

  // Install the Internet stack and assign IP addresses.
  InternetStackHelper stack;
  stack.Install (nodes);

  Ipv4AddressHelper address;
  address.SetBase ("10.1.1.0", "255.255.255.0");

  Ipv4InterfaceContainer interfaces = address.Assign (devices);

  // Set up a packet sink at the destination (node 1) to receive the data.
  uint16_t port = 8080;
  Address sinkAddress (InetSocketAddress (interfaces.GetAddress (1), port));
  PacketSinkHelper packetSinkHelper ("ns3::TcpSocketFactory", InetSocketAddress (Ipv4Address::GetAny (), port));
  ApplicationContainer sinkApps = packetSinkHelper.Install (nodes.Get (1));
  sinkApps.Start (Seconds (0.0));
  sinkApps.Stop (Seconds (10.0));

  // Set up the AIMD Application on the source node (node 0).
  Ptr<Socket> sourceSocket = Socket::CreateSocket (nodes.Get (0), TcpSocketFactory::GetTypeId ());
  Ptr<AIMDApplication> app = CreateObject<AIMDApplication> ();
  app->Setup (sourceSocket, sinkAddress, 1024, DataRate ("1Mbps"));
  nodes.Get (0)->AddApplication (app);
  app->SetStartTime (Seconds (1.0));
  app->SetStopTime (Seconds (120.0));

  // Start the AIMD application, feeding it with the dataset.
  app->SendPacket(dataset, 0);

  Simulator::Run ();
  Simulator::Destroy ();
  
  app->PrintMetrics();

  std::cout << "Simulation finished." << std::endl;
  return 0;
}



// Code assistance generated by ChatGPT. Source: OpenAI (2024). Available at: https://chat.openai.com
