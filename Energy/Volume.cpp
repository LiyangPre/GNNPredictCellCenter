/* ---------------------------------------------------------------------------------
 * Copyright 2021-2023 Tao Zhang
 *
 * This file is part of TVM.
 *
 * TVM is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as
 * published by the Free Software Foundation,
 * either version 3 of the License,
 * or (at your option) any later version.
 *
 * TVM is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty
 * of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 * See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with TVM. If not, see <https://www.gnu.org/licenses/>.
 *
 * Author: Tao Zhang @ Shanghai Jiao Tong University, zhangtao.scholar@sjtu.edu.cn
 * Coauthor: Jennifer Schwarz @ Syracuse University, jschwarz@physics.syr.edu
 * ---------------------------------------------------------------------------------
 */

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <unordered_map>
#include <deque>

#include "Volume.h"

using namespace std;

Volume::Volume(Run * run) {
    run_ = run;
    kv_ = 10.;  // 0.1, 1, 10, 100, 1000
    totalVolume_ = 0.;
    energy_ = 0.;
}

int     Volume::updateForces() {
    // reset all volumeForce values in vertices
    for (auto vertex : run_->vertices_) {
        for (int m = 0; m < 3; m++) {
            vertex->volumeForce_[m] = 0.;
        }
    }

    // update volume of each cell, and direction of polygons in each cell
    updateVolume();

    // update pressure in each cell
    updatePressure();

    // ========== PARALLEL FORCE COMPUTATION WITH THREAD BUFFERS ==========
    #pragma omp parallel
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        auto& localBuf = run_->threadVolumeForces_[tid];
        
        // Zero this thread's buffer
        for (auto& arr : localBuf) {
            arr[0] = 0.0; arr[1] = 0.0; arr[2] = 0.0;
        }
        
        #pragma omp for
        for (size_t c = 0; c < run_->cells_.size(); c++) {
            Cell* cell = run_->cells_[c];
            if (cell->type_ < 0) {
                continue;
            }
            for (auto polygon : cell->polygons_) {
                updatePolygonForcesBuffered(cell, polygon, localBuf);
            }
        }
    }
    run_->reduceVolumeForces();
    // =====================================================================

    return 0;
}

int Volume::updatePolygonDirections() {
    run_->updatePolygonVertices();
    run_->updatePolygonCells();
    for (auto cell : run_->cells_) {
        if (cell->type_ < 0) {
            continue;
        }
        cell->updatePolygonDirections();
    }
    
    // Initialize visited map: mark negative cells as visited, non-negative as unvisited
    std::unordered_map<long int, bool> visited;
    for (auto cell : run_->cells_) {
        visited[cell->id_] = (cell->type_ < 0);
    }

    // Process each connected component of non-negative cells
    for (auto cell : run_->cells_) {
        if (cell->type_ < 0 || visited[cell->id_]) continue;
        
        std::deque<Cell *> queueCells;
        visited[cell->id_] = true;
        queueCells.push_back(cell);
        
        while (!queueCells.empty()) {
            Cell *cur = queueCells.front();
            queueCells.pop_front();
            
            for (auto polygon : cur->polygons_) {
                // Find adjacent non-negative cell (skip current and negative cells)
                Cell *next = nullptr;
                for (auto c : polygon->cells_) {
                    if (c != cur && c->type_ >= 0) {
                        next = c;
                        break;
                    }
                }
                if (!next) continue;
                
                if (!visited[next->id_]) {
                    visited[next->id_] = true;
                    queueCells.push_back(next);
                    
                    // Fix direction if shared polygon has same orientation
                    if (cur->polygonDirections_[polygon->id_] == next->polygonDirections_[polygon->id_]) {
                        for (auto p : next->polygons_) {
                            next->polygonDirections_[p->id_] = !next->polygonDirections_[p->id_];
                        }
                    }
                }
            }
        }
    }

    updateVolume();
    
    // Check and fix volume for each connected component separately
    fixConnectedComponentVolumes();

    for (auto polygon : run_->emptySpace_->polygons_) {
        Cell *cell = polygon->cells_[0];
        if (cell->type_ < 0) {
            cell = polygon->cells_[1];
        }
        run_->emptySpace_->polygonDirections_[polygon->id_] = !cell->polygonDirections_[polygon->id_];
    }

    return 0;
}

int Volume::updateVolume() {
    // update cell volume
    totalVolume_ = 0.;
    for (auto cell : run_->cells_) {
        if (cell->type_ < 0) {
            continue;
        }
        cell->updateVolume();
        totalVolume_ += cell->volume_;
    }

    return 0;
}

int Volume::updatePressure() {
    for (auto cell : run_->cells_) {
        if (cell->type_ < 0) {
            continue;
        }
        //**EMPTY CELL CHECK**//
        if (cell->type_ == 0) {
            cell->pressure_ = (-1.0) * 2.0 * kv_ * (cell->volume_ - 1.0);
        } else {
            cell->pressure_ = (-1.0) * 2.0 * kv_ * (cell->volume_ - 1.0);
        }
    }

    return 0;
}

int Volume::updatePolygonForces(Cell *cell, Polygon *polygon) {
    double pressure = cell->pressure_;
    bool correctDirection = cell->polygonDirections_[polygon->id_];
    int Nv = polygon->vertices_.size();
    // reset volumeForce values of the polygon center
    for (int m = 0; m < 3; m++) {
        polygon->volumeForce_[m] = 0.;
    }

    double cv[Nv][3];   // the vectors pointing from polygon center to edge vertices
    for (int i = 0; i < Nv; i++) {
        for (int m = 0; m < 3; m++) {
            cv[i][m] = polygon->vertices_[i]->position_[m] - polygon->center_[m];
        }
        run_->box_->resetDistance(cv[i]);
    }
    for (int i = 0; i < Nv; i++) {
        // compute the vector of the triangle interface formed by polygon center, and edge vertices
        int j = (i + 1)%Nv;
        double interface[3];
        interface[0] = 0.5*(cv[i][1]*cv[j][2] - cv[j][1]*cv[i][2]);
        interface[1] = 0.5*(cv[j][0]*cv[i][2] - cv[i][0]*cv[j][2]);
        interface[2] = 0.5*(cv[i][0]*cv[j][1] - cv[j][0]*cv[i][1]);
        // make the interface vector pointing outwards
        if (!correctDirection) {
            for (int m = 0; m < 3; m++) {
                interface[m] = (-1.0)*interface[m];
            }
        }
        // update volumeForces
        Vertex * v0 = polygon->vertices_[i];
        Vertex * v1 = polygon->vertices_[j];
        //**EMPTY CELL CHECK**//
        if (cell->type_ == 0) {
            if (v0->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    v0->volumeForce_[m] = v0->volumeForce_[m] + 1.0/3.0*pressure*interface[m];
                }
            }
            if (v1->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    v1->volumeForce_[m] = v1->volumeForce_[m] + 1.0/3.0*pressure*interface[m];
                }
            }
            for (int m = 0; m < 3; m++) {
                polygon->volumeForce_[m] = polygon->volumeForce_[m] + 1.0/3.0*pressure*interface[m];
            }
        } else {
            for (int m = 0; m < 3; m++) {
                v0->volumeForce_[m] = v0->volumeForce_[m] + 1.0 / 3.0 * pressure * interface[m];
                v1->volumeForce_[m] = v1->volumeForce_[m] + 1.0 / 3.0 * pressure * interface[m];
                polygon->volumeForce_[m] = polygon->volumeForce_[m] + 1.0 / 3.0 * pressure * interface[m];
            }
        }
    }

    // redistribute polygon center volumeForces back to vertices
    double sum_l = 0.;
    for (int i = 0; i < polygon->edges_.size(); i++) {
        sum_l += polygon->edges_[i]->length_;
    }
    for (int i = 0; i < polygon->edges_.size(); i++) {
        double weight = polygon->edges_[i]->length_/sum_l;
        for (int k = 0; k < 2; k++) {
            Vertex *vertex = polygon->edges_[i]->vertices_[k];
            //**EMPTY CELL CHECK**//
            if (cell->type_ == 0 && vertex->type_ >= 3) {
                continue;
            }
            for (int m = 0; m < 3; m++) {
                vertex->volumeForce_[m] = vertex->volumeForce_[m] + 0.5*weight*polygon->volumeForce_[m];
            }
        }
    }

    return 0;
}

// NEW: Buffered version that writes to thread-local buffer instead of vertex->volumeForce_
int Volume::updatePolygonForcesBuffered(Cell *cell, Polygon *polygon, 
                                         std::vector<std::array<double, 3>>& localBuf) {
    double pressure = cell->pressure_;
    bool correctDirection = cell->polygonDirections_[polygon->id_];
    int Nv = polygon->vertices_.size();
    
    // Local accumulator for polygon center force
    double polygonForce[3] = {0., 0., 0.};

    double cv[Nv][3];
    for (int i = 0; i < Nv; i++) {
        for (int m = 0; m < 3; m++) {
            cv[i][m] = polygon->vertices_[i]->position_[m] - polygon->center_[m];
        }
        run_->box_->resetDistance(cv[i]);
    }
    for (int i = 0; i < Nv; i++) {
        int j = (i + 1)%Nv;
        double interface[3];
        interface[0] = 0.5*(cv[i][1]*cv[j][2] - cv[j][1]*cv[i][2]);
        interface[1] = 0.5*(cv[j][0]*cv[i][2] - cv[i][0]*cv[j][2]);
        interface[2] = 0.5*(cv[i][0]*cv[j][1] - cv[j][0]*cv[i][1]);
        if (!correctDirection) {
            for (int m = 0; m < 3; m++) {
                interface[m] = (-1.0)*interface[m];
            }
        }
        Vertex * v0 = polygon->vertices_[i];
        Vertex * v1 = polygon->vertices_[j];
        size_t id0 = v0->index_;
        size_t id1 = v1->index_;
        
        if (cell->type_ == 0) {
            if (v0->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    localBuf[id0][m] += 1.0/3.0*pressure*interface[m];
                }
            }
            if (v1->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    localBuf[id1][m] += 1.0/3.0*pressure*interface[m];
                }
            }
            for (int m = 0; m < 3; m++) {
                polygonForce[m] += 1.0/3.0*pressure*interface[m];
            }
        } else {
            for (int m = 0; m < 3; m++) {
                localBuf[id0][m] += 1.0/3.0*pressure*interface[m];
                localBuf[id1][m] += 1.0/3.0*pressure*interface[m];
                polygonForce[m] += 1.0/3.0*pressure*interface[m];
            }
        }
    }

    // redistribute polygon center volumeForces back to vertices
    double sum_l = 0.;
    for (int i = 0; i < polygon->edges_.size(); i++) {
        sum_l += polygon->edges_[i]->length_;
    }
    for (int i = 0; i < polygon->edges_.size(); i++) {
        double weight = polygon->edges_[i]->length_/sum_l;
        for (int k = 0; k < 2; k++) {
            Vertex *vertex = polygon->edges_[i]->vertices_[k];
            size_t vid = vertex->index_;
            if (cell->type_ == 0 && vertex->type_ >= 3) {
                continue;
            }
            for (int m = 0; m < 3; m++) {
                localBuf[vid][m] += 0.5*weight*polygonForce[m];
            }
        }
    }

    return 0;
}


int Volume::updateEnergy() {
    energy_ = 0.;
    for (auto cell : run_->cells_) {
        //**EMPTY CELL CHECK**//
        if (cell->type_ <= 0) {
            continue;
        }
        energy_ += kv_*pow(cell->volume_-1.0, 2.0);
    }

    return 0;
}

int Volume::fixConnectedComponentVolumes() {
    // Create a visited map to track processed cells
    std::unordered_map<long int, bool> visited;
    for (auto cell : run_->cells_) {
        visited[cell->id_] = (cell->type_ < 0);  // Mark negative cells as already visited
    }

    // Process each connected component
    for (auto cell : run_->cells_) {
        if (cell->type_ < 0 || visited[cell->id_]) continue;
        
        // Find all cells in this connected component
        std::vector<Cell*> component;
        std::deque<Cell*> queue;
        
        visited[cell->id_] = true;
        queue.push_back(cell);
        component.push_back(cell);
        
        while (!queue.empty()) {
            Cell* current = queue.front();
            queue.pop_front();
            
            // Find all adjacent cells through shared polygons
            for (auto polygon : current->polygons_) {
                for (auto adjacentCell : polygon->cells_) {
                    if (adjacentCell->type_ >= 0 && !visited[adjacentCell->id_]) {
                        visited[adjacentCell->id_] = true;
                        queue.push_back(adjacentCell);
                        component.push_back(adjacentCell);
                    }
                }
            }
        }
        
        // Calculate volume for this connected component
        double componentVolume = 0.0;
        for (auto componentCell : component) {
            componentVolume += componentCell->volume_;
        }
        
        // If component volume is negative, flip all polygon directions in this component
        if (componentVolume < 0) {
            for (auto componentCell : component) {
                for (auto polygon : componentCell->polygons_) {
                    componentCell->polygonDirections_[polygon->id_] = !componentCell->polygonDirections_[polygon->id_];
                }
            }
            
            // Recalculate volumes for this component after flipping
            for (auto componentCell : component) {
                componentCell->updateVolume();
            }
            
            // Optional: Print debug information
            double newComponentVolume = 0.0;
            for (auto componentCell : component) {
                newComponentVolume += componentCell->volume_;
            }
            
            // std::cout << "Fixed connected component with " << component.size() 
            //           << " cells. Volume changed from " << componentVolume 
            //           << " to " << newComponentVolume << std::endl;
        }
    }
    
    // Recalculate total volume after all fixes
    updateVolume();
    
    return 0;
}

int Volume::fixConnectedComponentVolumesAdvanced() {
    // Alternative advanced version that considers geometric properties
    std::unordered_map<long int, bool> visited;
    for (auto cell : run_->cells_) {
        visited[cell->id_] = (cell->type_ < 0);
    }

    for (auto cell : run_->cells_) {
        if (cell->type_ < 0 || visited[cell->id_]) continue;
        
        // Find connected component
        std::vector<Cell*> component;
        std::deque<Cell*> queue;
        visited[cell->id_] = true;
        queue.push_back(cell);
        component.push_back(cell);
        
        while (!queue.empty()) {
            Cell* current = queue.front();
            queue.pop_front();
            
            for (auto polygon : current->polygons_) {
                for (auto adjacentCell : polygon->cells_) {
                    if (adjacentCell->type_ >= 0 && !visited[adjacentCell->id_]) {
                        visited[adjacentCell->id_] = true;
                        queue.push_back(adjacentCell);
                        component.push_back(adjacentCell);
                    }
                }
            }
        }
        
        // Calculate component volume and centroid
        double componentVolume = 0.0;
        double centroid[3] = {0.0, 0.0, 0.0};
        
        for (auto componentCell : component) {
            componentVolume += componentCell->volume_;
            for (int i = 0; i < 3; i++) {
                centroid[i] += componentCell->center_[i] * componentCell->volume_;
            }
        }
        
        if (componentVolume != 0.0) {
            for (int i = 0; i < 3; i++) {
                centroid[i] /= componentVolume;
            }
        }
        
        // Check if volume orientation is correct by examining a sample polygon
        bool needsFlip = false;
        if (componentVolume < 0) {
            needsFlip = true;
        } else if (component.size() > 1) {
            // Additional check: verify orientation consistency within component
            // by checking if polygon normals point consistently outward from centroid
            int incorrectOrientations = 0;
            int totalChecked = 0;
            
            for (auto componentCell : component) {
                for (auto polygon : componentCell->polygons_) {
                    // Check if polygon normal points away from component centroid
                    double direction[3];
                    for (int i = 0; i < 3; i++) {
                        direction[i] = polygon->center_[i] - centroid[i];
                    }
                    
                    // Calculate polygon normal
                    double normal[3] = {0.0, 0.0, 0.0};
                    int Nv = polygon->vertices_.size();
                    if (Nv >= 3) {
                        for (int i = 0; i < Nv; i++) {
                            int j = (i + 1) % Nv;
                            double v1[3], v2[3];
                            for (int k = 0; k < 3; k++) {
                                v1[k] = polygon->vertices_[i]->position_[k] - polygon->center_[k];
                                v2[k] = polygon->vertices_[j]->position_[k] - polygon->center_[k];
                            }
                            normal[0] += v1[1] * v2[2] - v1[2] * v2[1];
                            normal[1] += v1[2] * v2[0] - v1[0] * v2[2];
                            normal[2] += v1[0] * v2[1] - v1[1] * v2[0];
                        }
                        
                        // Apply current direction
                        if (!componentCell->polygonDirections_[polygon->id_]) {
                            for (int k = 0; k < 3; k++) normal[k] = -normal[k];
                        }
                        
                        // Check dot product
                        double dot = normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2];
                        if (dot < 0) incorrectOrientations++;
                        totalChecked++;
                    }
                }
            }
            
            // If more than half of the orientations are incorrect, flip the component
            if (totalChecked > 0 && incorrectOrientations > totalChecked / 2) {
                needsFlip = true;
            }
        }
        
        if (needsFlip) {
            for (auto componentCell : component) {
                for (auto polygon : componentCell->polygons_) {
                    componentCell->polygonDirections_[polygon->id_] = !componentCell->polygonDirections_[polygon->id_];
                }
                componentCell->updateVolume();
            }
            
            std::cout << "Advanced fix: Flipped connected component with " << component.size() 
                      << " cells. Original volume: " << componentVolume << std::endl;
        }
    }
    
    updateVolume();
    return 0;
}