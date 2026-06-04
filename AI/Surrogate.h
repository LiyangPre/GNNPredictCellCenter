/* ---------------------------------------------------------------------------------
 * AI Surrogate for CytoMatrix3DM
 *
 * Python-backed inference: writes binary temp files, calls Python client,
 * reads predictions back. No LibTorch dependency in C++.
 * ---------------------------------------------------------------------------------
 */

#ifndef SURROGATE_H_INCLUDED
#define SURROGATE_H_INCLUDED

#include <string>
#include <vector>
#include <array>

class Run;

class Surrogate {
public:
    Surrogate();
    ~Surrogate();

    // Load model path and norm stats from disk.
    // modelPath:     TorchScript .pt file (used by Python client)
    // normStatsPath: binary norm_stats.bin
    // Returns 0 on success.
    int loadModel(const std::string& modelPath, const std::string& normStatsPath);

    // Build node features from Run state, run inference via Python, and apply
    // predicted centroid displacements to the mesh vertices.
    // mode: 0 = AI only, 1 = AI warm-start (caller handles relaxation)
    // relaxIter: unused in Python-backed mode (kept for API compatibility)
    // Returns 0 on success.
    int predictAndApply(Run* run, int mode = 1, int relaxIter = 50);

    // Check if model is loaded and ready.
    bool isReady() const { return ready_; }

private:
    bool ready_;
    std::string modelPath_;
    std::string normStatsPath_;

    // Normalization stats
    std::vector<float> xMean_, xStd_, yMean_, yStd_;
    int inChannels_;

    // Internal helpers
    std::vector<std::vector<float>> buildFeatures(Run* run);
    std::vector<std::vector<long>> buildEdgeIndex(Run* run);
    void writeInputBin(const std::string& path,
                       const std::vector<std::vector<float>>& features,
                       const std::vector<std::vector<long>>& edges);
    std::vector<std::vector<float>> readOutputBin(const std::string& path);
    void applyDisplacements(Run* run, const std::vector<std::vector<float>>& disp);
};

#endif // SURROGATE_H_INCLUDED
