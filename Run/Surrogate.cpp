/* ---------------------------------------------------------------------------------
 * AI Surrogate Implementation (Python-backed, no LibTorch in C++)
 *
 * Extracts features, writes binary temp file, calls Python inference client,
 * reads predictions, applies displacements.
 * ---------------------------------------------------------------------------------
 */

#include <sstream>
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cmath>
#include <unordered_map>
#include <map>
#include <algorithm>
#include <chrono>

#include "Surrogate.h"
#include "Run.h"
#include "Box.h"
#include "../Cell/Cell.h"
#include "../Polygon/Polygon.h"
#include "../Vertex/Vertex.h"
#include "../Edge/Edge.h"
#include "../Energy/Volume.h"
#include "../Energy/Interface.h"
#include "../Energy/FiberLink.h"
#include "../ECM/Node.h"
#include "../ECM/Link.h"

using namespace std;

Surrogate::Surrogate() : ready_(false), inChannels_(16) {}

Surrogate::~Surrogate() {}

int Surrogate::loadModel(const string& modelPath, const string& normStatsPath) {
    // Verify files exist
    ifstream testModel(modelPath, ios::binary);
    if (!testModel.is_open()) {
        cerr << "[AI Surrogate] Model file not found: " << modelPath << endl;
        return 1;
    }
    testModel.close();

    ifstream testNorm(normStatsPath, ios::binary);
    if (!testNorm.is_open()) {
        cerr << "[AI Surrogate] Norm stats file not found: " << normStatsPath << endl;
        return 1;
    }
    testNorm.close();

    modelPath_ = modelPath;
    normStatsPath_ = normStatsPath;

    // Load norm stats binary file
    // Format: 4 ints (dims), then xMean, xStd, yMean, yStd as float32
    ifstream fin(normStatsPath, ios::binary);
    int xm_dim, xs_dim, ym_dim, ys_dim;
    fin.read(reinterpret_cast<char*>(&xm_dim), sizeof(int));
    fin.read(reinterpret_cast<char*>(&xs_dim), sizeof(int));
    fin.read(reinterpret_cast<char*>(&ym_dim), sizeof(int));
    fin.read(reinterpret_cast<char*>(&ys_dim), sizeof(int));

    xMean_.resize(xm_dim);
    xStd_.resize(xs_dim);
    yMean_.resize(ym_dim);
    yStd_.resize(ys_dim);

    fin.read(reinterpret_cast<char*>(xMean_.data()), xm_dim * sizeof(float));
    fin.read(reinterpret_cast<char*>(xStd_.data()), xs_dim * sizeof(float));
    fin.read(reinterpret_cast<char*>(yMean_.data()), ym_dim * sizeof(float));
    fin.read(reinterpret_cast<char*>(yStd_.data()), ys_dim * sizeof(float));
    fin.close();

    inChannels_ = xm_dim;
    ready_ = true;
    cout << "[AI Surrogate] Model path: " << modelPath << endl;
    cout << "[AI Surrogate] Norm stats loaded. Features=" << inChannels_ << endl;
    return 0;
}

// Build 16 features per real cell, matching dumpCellStateCSV exactly
vector<vector<float>> Surrogate::buildFeatures(Run* run) {
    // Ensure fresh geometry
    run->updateGeoinfo();
    run->updateCellShapeIndex();
    run->updatePolygonCells();
    run->updateVertexCells();
    run->updateEdgeCells();
    run->volume_->updateVolume();
    run->volume_->updatePressure();
    for (auto poly : run->polygons_) {
        poly->updateArea();
    }
    run->interface_->updateTension();

    // Pre-accumulate link forces per cell
    unordered_map<long int, array<double, 3>> cellLinkForce;
    unordered_map<long int, int> cellLinkCount;
    for (auto cell : run->cells_) {
        cellLinkForce[cell->id_] = {0., 0., 0.};
        cellLinkCount[cell->id_] = 0;
    }
    for (auto link : run->links_) {
        Polygon* poly = link->polygon_;
        if (!poly) continue;
        Node* node = link->node_;
        for (auto c : poly->cells_) {
            if (c->type_ > 0) {
                double dx[3];
                dx[0] = node->position_[0] - poly->center_[0];
                dx[1] = node->position_[1] - poly->center_[1];
                dx[2] = node->position_[2] - poly->center_[2];
                run->box_->resetDistance(dx);
                double l = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
                double Fabs = run->fiberLink_->ks_ * (-1. + link->l0_ / l);
                cellLinkForce[c->id_][0] += (-1.0) * Fabs * dx[0];
                cellLinkForce[c->id_][1] += (-1.0) * Fabs * dx[1];
                cellLinkForce[c->id_][2] += (-1.0) * Fabs * dx[2];
                cellLinkCount[c->id_]++;
            }
        }
    }

    vector<vector<float>> features;
    for (auto cell : run->cells_) {
        if (cell->type_ <= 0) continue; // skip ghosts

        // Centroid (periodic-aware)
        double center[3] = {0., 0., 0.};
        double reference[3];
        for (int m = 0; m < 3; m++) reference[m] = cell->vertices_[0]->position_[m];
        for (auto vertex : cell->vertices_) {
            double dx[3];
            for (int m = 0; m < 3; m++) dx[m] = vertex->position_[m] - reference[m];
            run->box_->resetDistance(dx);
            for (int m = 0; m < 3; m++) center[m] += dx[m];
        }
        for (int m = 0; m < 3; m++) {
            center[m] = center[m] / cell->vertices_.size() + reference[m];
        }
        run->box_->resetPosition(center);

        double surfaceArea = 0.;
        int nBoundaryFaces = 0;
        double meanTension = 0.;
        double meanEmptyTension = 0.;
        int nNeighbors = 0;
        int nPolygons = cell->polygons_.size();

        for (auto poly : cell->polygons_) {
            surfaceArea += poly->area_;
            if (poly->type_ == 2) nBoundaryFaces++;
            meanTension += poly->tension_;
            meanEmptyTension += poly->emptyTension_;
            if (poly->cells_.size() == 2) nNeighbors++;
        }
        if (nPolygons > 0) {
            meanTension /= nPolygons;
            meanEmptyTension /= nPolygons;
        }

        auto& lf = cellLinkForce[cell->id_];
        int nLinks = cellLinkCount[cell->id_];
        double shear_step = static_cast<double>(run->count_shear);

        vector<float> f(inChannels_);
        // Order must match Python training exactly:
        f[0]  = static_cast<float>(cell->volume_);
        f[1]  = static_cast<float>(cell->pressure_);
        f[2]  = static_cast<float>(cell->shapeIndex_);
        f[3]  = static_cast<float>(center[0]);
        f[4]  = static_cast<float>(center[1]);
        f[5]  = static_cast<float>(center[2]);
        f[6]  = static_cast<float>(surfaceArea);
        f[7]  = static_cast<float>(nNeighbors);
        f[8]  = static_cast<float>(nBoundaryFaces);
        f[9]  = static_cast<float>(nLinks);
        f[10] = static_cast<float>(lf[0]);
        f[11] = static_cast<float>(lf[1]);
        f[12] = static_cast<float>(lf[2]);
        f[13] = static_cast<float>(meanTension);
        f[14] = static_cast<float>(meanEmptyTension);
        f[15] = static_cast<float>(shear_step);

        features.push_back(f);
    }
    return features;
}

// Build edge list from shared polygon topology
vector<vector<long>> Surrogate::buildEdgeIndex(Run* run) {
    unordered_map<Cell*, int> cellIdx;
    int idx = 0;
    for (auto cell : run->cells_) {
        if (cell->type_ <= 0) continue;
        cellIdx[cell] = idx++;
    }

    unordered_map<long, vector<Cell*>> polyToCells;
    for (auto cell : run->cells_) {
        if (cell->type_ <= 0) continue;
        for (auto poly : cell->polygons_) {
            polyToCells[poly->id_].push_back(cell);
        }
    }

    vector<vector<long>> edges(2);
    for (auto& kv : polyToCells) {
        auto& cids = kv.second;
        if (cids.size() == 2) {
            auto it0 = cellIdx.find(cids[0]);
            auto it1 = cellIdx.find(cids[1]);
            if (it0 != cellIdx.end() && it1 != cellIdx.end()) {
                int a = it0->second;
                int b = it1->second;
                edges[0].push_back(a);
                edges[1].push_back(b);
                edges[0].push_back(b);
                edges[1].push_back(a);
            }
        }
    }
    return edges;
}

void Surrogate::writeInputBin(const string& path,
                              const vector<vector<float>>& features,
                              const vector<vector<long>>& edges) {
    ofstream fout(path, ios::binary);
    int nNodes = features.size();
    int nEdges = edges[0].size();
    int inCh = inChannels_;

    fout.write(reinterpret_cast<char*>(&nNodes), sizeof(int));
    fout.write(reinterpret_cast<char*>(&nEdges), sizeof(int));
    fout.write(reinterpret_cast<char*>(&inCh), sizeof(int));

    for (auto& row : features) {
        fout.write(reinterpret_cast<const char*>(row.data()), inCh * sizeof(float));
    }

    for (int i = 0; i < nEdges; i++) {
        int64_t src = edges[0][i];
        int64_t dst = edges[1][i];
        fout.write(reinterpret_cast<char*>(&src), sizeof(int64_t));
        fout.write(reinterpret_cast<char*>(&dst), sizeof(int64_t));
    }
    fout.close();
}

vector<vector<float>> Surrogate::readOutputBin(const string& path) {
    ifstream fin(path, ios::binary);
    int nNodes;
    fin.read(reinterpret_cast<char*>(&nNodes), sizeof(int));
    vector<vector<float>> disp(nNodes, vector<float>(3));
    for (int i = 0; i < nNodes; i++) {
        float buf[3];
        fin.read(reinterpret_cast<char*>(buf), 3 * sizeof(float));
        disp[i][0] = buf[0];
        disp[i][1] = buf[1];
        disp[i][2] = buf[2];
    }
    fin.close();
    return disp;
}

// Apply predicted centroid displacements to vertices.
void Surrogate::applyDisplacements(Run* run, const vector<vector<float>>& disp) {
    vector<Cell*> realCells;
    for (auto cell : run->cells_) {
        if (cell->type_ > 0) realCells.push_back(cell);
    }
    if (realCells.size() != disp.size()) {
        cerr << "[AI Surrogate] Cell count mismatch! " << realCells.size() << " vs " << disp.size() << endl;
        return;
    }

    unordered_map<Vertex*, array<double, 4>> vertexDisp; // [sum_x, sum_y, sum_z, count]
    for (size_t i = 0; i < realCells.size(); i++) {
        Cell* cell = realCells[i];
        for (auto v : cell->vertices_) {
            auto it = vertexDisp.find(v);
            if (it == vertexDisp.end()) {
                vertexDisp[v] = {disp[i][0], disp[i][1], disp[i][2], 1.0};
            } else {
                it->second[0] += disp[i][0];
                it->second[1] += disp[i][1];
                it->second[2] += disp[i][2];
                it->second[3] += 1.0;
            }
        }
    }

    for (auto& kv : vertexDisp) {
        Vertex* v = kv.first;
        auto& acc = kv.second;
        double avgDx = acc[0] / acc[3];
        double avgDy = acc[1] / acc[3];
        double avgDz = acc[2] / acc[3];
        v->position_[0] += avgDx;
        v->position_[1] += avgDy;
        v->position_[2] += avgDz;
    }

    run->updateGeoinfo();
}

int Surrogate::predictAndApply(Run* run, int mode, int relaxIter) {
    if (!ready_) {
        cerr << "[AI Surrogate] Model not loaded. Falling back to FIRE." << endl;
        return 1;
    }

    auto start = chrono::steady_clock::now();

    // Build features
    vector<vector<float>> features = buildFeatures(run);
    int nNodes = features.size();
    if (nNodes == 0) {
        cerr << "[AI Surrogate] No real cells found." << endl;
        return 1;
    }

    // Build edge index
    vector<vector<long>> edges = buildEdgeIndex(run);

    // Write temp input file
    string tmpBase = "ai_surrogate_tmp_" + to_string(run->count_shear);
    string inputPath = tmpBase + "_in.bin";
    string outputPath = tmpBase + "_out.bin";

    writeInputBin(inputPath, features, edges);

    // Call Python inference client
    // On Windows, cmd.exe interprets '/' as switch delimiters, so we must
    // use backslashes in the command string.
    auto toBackslash = [](string s) {
        for (char& c : s) if (c == '/') c = '\\';
        return s;
    };
    ostringstream cmd;
    cmd << "scripts\\ai\\venv\\Scripts\\python.exe scripts\\ai\\inference_client.py"
        << " --model " << toBackslash(modelPath_)
        << " --norm " << toBackslash(normStatsPath_)
        << " --input " << toBackslash(inputPath)
        << " --output " << toBackslash(outputPath);

    int ret = system(cmd.str().c_str());
    if (ret != 0) {
        cerr << "[AI Surrogate] Python inference failed with code " << ret << endl;
        remove(inputPath.c_str());
        return 1;
    }

    // Read predictions
    vector<vector<float>> displacements = readOutputBin(outputPath);
    if ((int)displacements.size() != nNodes) {
        cerr << "[AI Surrogate] Output node count mismatch!" << endl;
        remove(inputPath.c_str());
        remove(outputPath.c_str());
        return 1;
    }

    // Apply to vertices
    applyDisplacements(run, displacements);

    // Cleanup temp files
    remove(inputPath.c_str());
    remove(outputPath.c_str());

    auto end = chrono::steady_clock::now();
    auto elapsed = chrono::duration_cast<chrono::milliseconds>(end - start).count();
    cout << "[AI Surrogate] Prediction applied in " << elapsed << " ms ("
         << nNodes << " cells, " << edges[0].size() << " edges)" << endl;

    return 0;
}
