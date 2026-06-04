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

#include "Interface.h"

using namespace std;

Interface::Interface(Run * run) {
    run_ = run;
    s0_ = 5.40; // 0~5.82
    kL_ = 1.0;
    energy_ = 0.;
}

int     Interface::updateForces() {
    // reset all interfaceForce values in vertices
    for (auto vertex : run_->vertices_) {
        for (int m = 0; m < 3; m++) {
            vertex->interfaceForce_[m] = 0.;
        }
    }

    // update area of each polygon
    for (auto polygon : run_->polygons_) {
        polygon->updateArea();
    }

    // update tension in each polygon
    updateTension();

    // ========== PARALLEL INTERFACE FORCE COMPUTATION ==========
    #pragma omp parallel
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        auto& localBuf = run_->threadInterfaceForces_[tid];
        
        for (auto& arr : localBuf) {
            arr[0] = 0.0; arr[1] = 0.0; arr[2] = 0.0;
        }
        
        #pragma omp for
        for (size_t p = 0; p < run_->polygons_.size(); p++) {
            updatePolygonForcesBuffered(run_->polygons_[p], localBuf);
        }
    }
    run_->reduceInterfaceForces();
    // ==========================================================

    return 0;
}

int Interface::updatePolygonForces(Polygon *polygon) {
    // reset interfaceForce values of the polygon center
    for (int m = 0; m < 3; m++) {
        polygon->interfaceForce_[m] = 0.;
        polygon->interfaceEmptyForce_[m] = 0.;
    }

    // the polygon center is the reference point
    for (int i = 0; i < polygon->edges_.size(); i++) {
        Edge * edge = polygon->edges_[i];
        // the vectors pointing from polygon center to edge vertices
        double cv[2][3];
        for (int k = 0; k < 2; k++) {
            Vertex * vertex = edge->vertices_[k];
            for (int m = 0; m < 3; m++) {
                cv[k][m] = vertex->position_[m] - polygon->center_[m];
            }
            run_->box_->resetDistance(cv[k]);
        }
        // the edge vector
        double vv[3];
        for (int m = 0; m < 3; m++) {
            vv[m] = cv[1][m] - cv[0][m];
            // vv[m] = edge->vv_[m];
        }
        // compute the normal vector of the triangle interface formed by polygon center, and edge vertices
        double nv[3];
        nv[0] = cv[0][1]*cv[1][2] - cv[1][1]*cv[0][2];
        nv[1] = cv[1][0]*cv[0][2] - cv[0][0]*cv[1][2];
        nv[2] = cv[0][0]*cv[1][1] - cv[1][0]*cv[0][1];
        double norm_nv = sqrt(nv[0]*nv[0] + nv[1]*nv[1] + nv[2]*nv[2]);

        if (norm_nv < 1e-10) {
            continue;
        }
        
        nv[0] = nv[0] / norm_nv;
        nv[1] = nv[1] / norm_nv;
        nv[2] = nv[2] / norm_nv;
        // compute forces on triangle edges
        double Fcv0[3];
        double Fcv1[3];
        double Fvv[3];
        Fvv[0] = nv[1]*vv[2] - vv[1]*nv[2];
        Fvv[1] = vv[0]*nv[2] - nv[0]*vv[2];
        Fvv[2] = nv[0]*vv[1] - vv[0]*nv[1];
        Fcv0[0] = nv[1]*cv[0][2] - cv[0][1]*nv[2];
        Fcv0[1] = cv[0][0]*nv[2] - nv[0]*cv[0][2];
        Fcv0[2] = nv[0]*cv[0][1] - cv[0][0]*nv[1];
        Fcv1[0] = cv[1][1]*nv[2] - nv[1]*cv[1][2];
        Fcv1[1] = nv[0]*cv[1][2] - cv[1][0]*nv[2];
        Fcv1[2] = cv[1][0]*nv[1] - nv[0]*cv[1][1];
        // update interfaceForces
        //**EMPTY CELL CHECK**//
        if (polygon->type_ == 0) {
            if (edge->vertices_[0]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    edge->vertices_[0]->interfaceForce_[m] = edge->vertices_[0]->interfaceForce_[m] + 0.5*polygon->emptyTension_*(Fcv0[m]+Fvv[m]);
                }
            }
            if (edge->vertices_[1]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    edge->vertices_[1]->interfaceForce_[m] = edge->vertices_[1]->interfaceForce_[m] + 0.5*polygon->emptyTension_*(Fcv1[m]+Fvv[m]);
                }
            }
            for (int m = 0; m < 3; m++) {
                polygon->interfaceEmptyForce_[m] = polygon->interfaceEmptyForce_[m] + 0.5*polygon->emptyTension_*(Fcv0[m]+Fcv1[m]);
            }
        } else if (polygon->type_ == 2) {
            if (edge->vertices_[0]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    edge->vertices_[0]->interfaceForce_[m] = edge->vertices_[0]->interfaceForce_[m] + 0.5*(polygon->tension_+polygon->emptyTension_)*(Fcv0[m]+Fvv[m]);
                }
            } else {
                for (int m = 0; m < 3; m++) {
                    edge->vertices_[0]->interfaceForce_[m] = edge->vertices_[0]->interfaceForce_[m] + 0.5*polygon->tension_*(Fcv0[m]+Fvv[m]);
                }
            }
            if (edge->vertices_[1]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    edge->vertices_[1]->interfaceForce_[m] = edge->vertices_[1]->interfaceForce_[m] + 0.5*(polygon->tension_+polygon->emptyTension_)*(Fcv1[m]+Fvv[m]);
                }
            } else {
                for (int m = 0; m < 3; m++) {
                    edge->vertices_[1]->interfaceForce_[m] = edge->vertices_[1]->interfaceForce_[m] + 0.5*polygon->tension_*(Fcv1[m]+Fvv[m]);
                }
            }
            for (int m = 0; m < 3; m++) {
                polygon->interfaceForce_[m] = polygon->interfaceForce_[m] + 0.5*polygon->tension_*(Fcv0[m]+Fcv1[m]);
                polygon->interfaceEmptyForce_[m] = polygon->interfaceEmptyForce_[m] + 0.5*polygon->emptyTension_*(Fcv0[m]+Fcv1[m]);
            }
        } else {
            for (int m = 0; m < 3; m++) {
                edge->vertices_[0]->interfaceForce_[m] =
                        edge->vertices_[0]->interfaceForce_[m] + 0.5 * polygon->tension_*(Fcv0[m] + Fvv[m]);
                edge->vertices_[1]->interfaceForce_[m] =
                        edge->vertices_[1]->interfaceForce_[m] + 0.5 * polygon->tension_*(Fcv1[m] + Fvv[m]);
                polygon->interfaceForce_[m] = polygon->interfaceForce_[m] + 0.5 * polygon->tension_*(Fcv0[m] + Fcv1[m]);
            }
        }
    }

    // redistribute polygon center interfaceForces back to vertices
    double sum_l = 0.;
    for (int i = 0; i < polygon->edges_.size(); i++) {
        sum_l += polygon->edges_[i]->length_;
    }
    for (int i = 0; i < polygon->edges_.size(); i++) {
        double weight = polygon->edges_[i]->length_/sum_l;
        for (int k = 0; k < 2; k++) {
            Vertex *vertex = polygon->edges_[i]->vertices_[k];
            //**EMPTY CELL CHECK**//
            if (polygon->type_ == 0) {
                if (vertex->type_ < 3) {
                    for (int m = 0; m < 3; m++) {
                        vertex->interfaceForce_[m] =
                                vertex->interfaceForce_[m] + 0.5 * weight * polygon->interfaceEmptyForce_[m];
                    }
                }
            } else if (polygon->type_ == 2) {
                for (int m = 0; m < 3; m++) {
                    vertex->interfaceForce_[m] = vertex->interfaceForce_[m] + 0.5*weight*polygon->interfaceForce_[m];
                }
                if (vertex->type_ < 3) {
                    for (int m = 0; m < 3; m++) {
                        vertex->interfaceForce_[m] =
                                vertex->interfaceForce_[m] + 0.5 * weight * polygon->interfaceEmptyForce_[m];
                    }
                }
            } else {
                for (int m = 0; m < 3; m++) {
                    vertex->interfaceForce_[m] = vertex->interfaceForce_[m] + 0.5*weight*polygon->interfaceForce_[m];
                }
            }
        }
    }

    return 0;
}

// Buffered version
int Interface::updatePolygonForcesBuffered(Polygon *polygon, 
                                            std::vector<std::array<double, 3>>& localBuf) {
    double polygonForce[3] = {0., 0., 0.};
    double polygonEmptyForce[3] = {0., 0., 0.};

    for (int i = 0; i < polygon->edges_.size(); i++) {
        Edge * edge = polygon->edges_[i];
        double cv[2][3];
        for (int k = 0; k < 2; k++) {
            Vertex * vertex = edge->vertices_[k];
            for (int m = 0; m < 3; m++) {
                cv[k][m] = vertex->position_[m] - polygon->center_[m];
            }
            run_->box_->resetDistance(cv[k]);
        }
        double vv[3];
        for (int m = 0; m < 3; m++) {
            vv[m] = cv[1][m] - cv[0][m];
        }
        double nv[3];
        nv[0] = cv[0][1]*cv[1][2] - cv[1][1]*cv[0][2];
        nv[1] = cv[1][0]*cv[0][2] - cv[0][0]*cv[1][2];
        nv[2] = cv[0][0]*cv[1][1] - cv[1][0]*cv[0][1];
        double norm_nv = sqrt(nv[0]*nv[0] + nv[1]*nv[1] + nv[2]*nv[2]);
        if (norm_nv < 1e-10) continue;
        
        nv[0] /= norm_nv; nv[1] /= norm_nv; nv[2] /= norm_nv;
        
        double Fcv0[3], Fcv1[3], Fvv[3];
        Fvv[0] = nv[1]*vv[2] - vv[1]*nv[2];
        Fvv[1] = vv[0]*nv[2] - nv[0]*vv[2];
        Fvv[2] = nv[0]*vv[1] - vv[0]*nv[1];
        Fcv0[0] = nv[1]*cv[0][2] - cv[0][1]*nv[2];
        Fcv0[1] = cv[0][0]*nv[2] - nv[0]*cv[0][2];
        Fcv0[2] = nv[0]*cv[0][1] - cv[0][0]*nv[1];
        Fcv1[0] = cv[1][1]*nv[2] - nv[1]*cv[1][2];
        Fcv1[1] = nv[0]*cv[1][2] - cv[1][0]*nv[2];
        Fcv1[2] = cv[1][0]*nv[1] - nv[0]*cv[1][1];
        
        size_t id0 = edge->vertices_[0]->index_;
        size_t id1 = edge->vertices_[1]->index_;
        
        if (polygon->type_ == 0) {
            if (edge->vertices_[0]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    localBuf[id0][m] += 0.5*polygon->emptyTension_*(Fcv0[m]+Fvv[m]);
                }
            }
            if (edge->vertices_[1]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    localBuf[id1][m] += 0.5*polygon->emptyTension_*(Fcv1[m]+Fvv[m]);
                }
            }
            for (int m = 0; m < 3; m++) {
                polygonEmptyForce[m] += 0.5*polygon->emptyTension_*(Fcv0[m]+Fcv1[m]);
            }
        } else if (polygon->type_ == 2) {
            if (edge->vertices_[0]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    localBuf[id0][m] += 0.5*(polygon->tension_+polygon->emptyTension_)*(Fcv0[m]+Fvv[m]);
                }
            } else {
                for (int m = 0; m < 3; m++) {
                    localBuf[id0][m] += 0.5*polygon->tension_*(Fcv0[m]+Fvv[m]);
                }
            }
            if (edge->vertices_[1]->type_ < 3) {
                for (int m = 0; m < 3; m++) {
                    localBuf[id1][m] += 0.5*(polygon->tension_+polygon->emptyTension_)*(Fcv1[m]+Fvv[m]);
                }
            } else {
                for (int m = 0; m < 3; m++) {
                    localBuf[id1][m] += 0.5*polygon->tension_*(Fcv1[m]+Fvv[m]);
                }
            }
            for (int m = 0; m < 3; m++) {
                polygonForce[m] += 0.5*polygon->tension_*(Fcv0[m]+Fcv1[m]);
                polygonEmptyForce[m] += 0.5*polygon->emptyTension_*(Fcv0[m]+Fcv1[m]);
            }
        } else {
            for (int m = 0; m < 3; m++) {
                localBuf[id0][m] += 0.5*polygon->tension_*(Fcv0[m]+Fvv[m]);
                localBuf[id1][m] += 0.5*polygon->tension_*(Fcv1[m]+Fvv[m]);
                polygonForce[m] += 0.5*polygon->tension_*(Fcv0[m]+Fcv1[m]);
            }
        }
    }

    // redistribute polygon center interfaceForces back to vertices
    double sum_l = 0.;
    for (int i = 0; i < polygon->edges_.size(); i++) {
        sum_l += polygon->edges_[i]->length_;
    }
    for (int i = 0; i < polygon->edges_.size(); i++) {
        double weight = polygon->edges_[i]->length_/sum_l;
        for (int k = 0; k < 2; k++) {
            Vertex *vertex = polygon->edges_[i]->vertices_[k];
            size_t vid = vertex->index_;
            if (polygon->type_ == 0) {
                if (vertex->type_ < 3) {
                    for (int m = 0; m < 3; m++) {
                        localBuf[vid][m] += 0.5*weight*polygonEmptyForce[m];
                    }
                }
            } else if (polygon->type_ == 2) {
                for (int m = 0; m < 3; m++) {
                    localBuf[vid][m] += 0.5*weight*polygonForce[m];
                }
                if (vertex->type_ < 3) {
                    for (int m = 0; m < 3; m++) {
                        localBuf[vid][m] += 0.5*weight*polygonEmptyForce[m];
                    }
                }
            } else {
                for (int m = 0; m < 3; m++) {
                    localBuf[vid][m] += 0.5*weight*polygonForce[m];
                }
            }
        }
    }

    return 0;
}


int Interface::updateTension() {
    // Reset tensions (serial)
    for (auto polygon : run_->polygons_) {
        polygon->tension_ = 0.;
        polygon->emptyTension_ = 0.;
    }
    
    // ========== PARALLEL TENSION ACCUMULATION WITH BUFFERS ==========
    #pragma omp parallel
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        auto& localBuf = run_->threadPolygonTensions_[tid];
        
        for (auto& arr : localBuf) {
            arr[0] = 0.0; arr[1] = 0.0;
        }
        
        #pragma omp for
        for (size_t c = 0; c < run_->cells_.size(); c++) {
            Cell* cell = run_->cells_[c];
            if (cell->type_ < 0) continue;
            
            double s = 0.;
            for (auto polygon : cell->polygons_) {
                s += polygon->area_;
            }
            
            if (cell->type_ == 0) {
                for (auto polygon : cell->polygons_) {
                    size_t pid = polygon->index_;
                    localBuf[pid][1] += 2.0 * (s - 5.6);  // emptyTension
                }
            } else {
                for (auto polygon : cell->polygons_) {
                    size_t pid = polygon->index_;
                    localBuf[pid][0] += 2.0 * (s - s0_);  // tension
                }
            }
        }
    }
    run_->reducePolygonTensions();
    // =================================================================
    
    // set interface tension with empty cells (serial — fast)
    for (auto polygon : run_->polygons_) {
        if (polygon->type_ == 2) {
            polygon->tension_ += kL_;
        }
        if (polygon->type_ == 0) {
            if (polygon->cells_[0]->type_ < 0 || polygon->cells_[1]->type_ < 0) {
                polygon->emptyTension_ += kL_;
            }
        }
    }

    return 0;
}

int Interface::updateEnergy() {
    energy_ = 0.;
    for (auto cell : run_->cells_) {
        //**EMPTY CELL CHECK**//
        if (cell->type_ <= 0) {
            continue;
        }
        double s = 0.;
        for (auto polygon : cell->polygons_) {
            s += polygon->area_;
        }
        energy_ += pow(s - s0_, 2.0);
    }

    return 0;
}
