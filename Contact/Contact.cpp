// Copyright June 2021 Tao Zhang @ Shanghai Jiao Tong University.  All Rights Reserved.
// Author: Tao Zhang @ Shanghai Jiao Tong University, zhangtao.scholar@sjtu.edu.cn
// Corresponding author: Jennifer Schwarz @ Syracuse University, jschwarz@physics.syr.edu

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

#include "Contact.h"

using namespace std;

MasterFace::MasterFace(Run * run, Polygon * polygon, Vertex * v1, Vertex * v2) {
    run_ = run;
    polygon_ = polygon;
    v1_ = v1;
    v2_ = v2;
    for (int i = 0; i < 3; i++) {
        contactForce_[i] = 0.;
    }
}

NTFPair::NTFPair(Node *slave, MasterFace *master) {
    slave_ = slave;
    master_ = master;
}

ETEPair::ETEPair(Node *slaveNode1, Node *slaveNode2, Edge *master) {
    slaveNode1_ = slaveNode1;
    slaveNode2_ = slaveNode2;
    master_ = master;
}

Contact::Contact(Run *run) {
    run_ = run;
    rc_ = 0.05;        // Cutoff radius for contact interaction (m) - below linker eq length (0.2)
    D_ = 1e-5;         // Adhesion energy density (J/m^2) - moderate repulsion
    a_ = 30.;          // Decay constant of the adhesive potential (1/m) - slower decay
    r0_ = rc_ - log(2.0)/a_;  // Equilibrium distance (~0.1) - within linker range
    dVrc_ = DV(rc_);   // Derivative of potential at cutoff radius
}

int Contact::updateNTFPairs() {
    // initialization
    for (auto nTFPair : nTFPairs_) {
        delete nTFPair;
    }
    nTFPairs_.clear();
    setMasterFaces();

    // update NTFPairs candidates
    for (auto polygon : run_->boundaryPolygons_) {
        if (polygon == nullptr) {
            continue;
        }
        if (std::find(run_->polygons_.begin(), run_->polygons_.end(), polygon) == run_->polygons_.end()) {
            continue;
        }
        for (auto node : run_->nodes_) {
            double dx[3];
            dx[0] = node->position_[0] - polygon->center_[0];
            dx[1] = node->position_[1] - polygon->center_[1];
            dx[2] = node->position_[2] - polygon->center_[2];
            run_->box_->resetDistance(dx);
            double dist = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
            if (dist > 0.5) {
                continue;
            }
            for (auto masterFace : polygon->masterFaces_) {
                Vertex * v1 = masterFace->v1_;
                Vertex * v2 = masterFace->v2_;
                double X[3];
                double a1[3];
                double a2[3];
                for (int m = 0; m < 3; m++) {
                    X[m] = node->position_[m] - polygon->center_[m];
                    a1[m] = v1->position_[m] - polygon->center_[m];
                    a2[m] = v2->position_[m] - polygon->center_[m];
                }
                run_->box_->resetDistance(X);
                run_->box_->resetDistance(a1);
                run_->box_->resetDistance(a2);
                double Xa1 = 0., Xa2 = 0., a11 = 0., a12 = 0., a22 = 0.;
                for (int m = 0; m < 3; m++) {
                    Xa1 += X[m] * a1[m];
                    Xa2 += X[m] * a2[m];
                    a11 += a1[m] * a1[m];
                    a12 += a1[m] * a2[m];
                    a22 += a2[m] * a2[m];
                }
                double e1, e2;
                double de = a12 * a12 - a11 * a22;
                e1 = (a12 * Xa2 - a22 * Xa1) / de;
                e2 = (a12 * Xa1 - a11 * Xa2) / de;
                double tol = 1e-6;
                // check e1, e2
                if (e1 + tol < 0. || e2 + tol < 0. || e1 + e2 > 1.0 + tol) {
                    continue;
                }
                // check gap
                double X12[3];  // vector from projection point to slave
                double gap;
                for (int m = 0; m < 3; m++) {
                    X12[m] = X[m] - e1 * a1[m] - e2 * a2[m];
                }
                gap = sqrt(X12[0]*X12[0] + X12[1]*X12[1] + X12[2]*X12[2]);
                if (gap > rc_) {
                    continue;
                }

                NTFPair * nTFPair = new NTFPair(node, masterFace);
                nTFPairs_.push_back(nTFPair);
            }
        }
    }

    return 0;
}

int Contact::updateETEPairs() {
    // initialization
    for (auto eTEPair : eTEPairs_) {
        delete eTEPair;
    }
    eTEPairs_.clear();

    // update ETEPairs candidates
    for (auto edge : run_->boundaryEdges_) {
        for (auto fiber : run_->fibers_) {
            for (int i = 0; i < fiber->nodes_.size() - 1; i++) {
                Node *ni = fiber->nodes_[i];
                Node *nj = fiber->nodes_[i + 1];
                double dx[3];
                dx[0] = nj->position_[0] - ni->position_[0];
                dx[1] = nj->position_[1] - ni->position_[1];
                dx[2] = nj->position_[2] - ni->position_[2];
                run_->box_->resetDistance(dx);
                dx[0] = ni->position_[0] + dx[0] / 2.0;
                dx[1] = ni->position_[1] + dx[1] / 2.0;
                dx[2] = ni->position_[2] + dx[2] / 2.0;
                dx[0] = dx[0] - edge->center_[0];
                dx[1] = dx[1] - edge->center_[1];
                dx[2] = dx[2] - edge->center_[2];
                run_->box_->resetDistance(dx);
                double dist = sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                if (dist > 0.5) {
                    continue;
                }

                Node *node21 = ni;
                Node *node22 = nj;
                Vertex * vertex11 = edge->vertices_[0];
                Vertex * vertex12 = edge->vertices_[1];
                double dxyz1[3], dxyz2[3], dxyz3[3];
                double dx1, dy1, dz1, dx2, dy2, dz2;
                double x122, y122, z122;
                double alpha, beta;
                dxyz1[0] = vertex12->position_[0] - vertex11->position_[0];
                dxyz1[1] = vertex12->position_[1] - vertex11->position_[1];
                dxyz1[2] = vertex12->position_[2] - vertex11->position_[2];
                dxyz2[0] = node22->position_[0] - node21->position_[0];
                dxyz2[1] = node22->position_[1] - node21->position_[1];
                dxyz2[2] = node22->position_[2] - node21->position_[2];
                dxyz3[0] = vertex12->position_[0] - node22->position_[0];
                dxyz3[1] = vertex12->position_[1] - node22->position_[1];
                dxyz3[2] = vertex12->position_[2] - node22->position_[2];
                run_->box_->resetDistance(dxyz1);
                run_->box_->resetDistance(dxyz2);
                run_->box_->resetDistance(dxyz3);
                dx1 = dxyz1[0];
                dy1 = dxyz1[1];
                dz1 = dxyz1[2];
                dx2 = dxyz2[0];
                dy2 = dxyz2[1];
                dz2 = dxyz2[2];
                x122 = dxyz3[0];
                y122 = dxyz3[1];
                z122 = dxyz3[2];
                alpha = ((dx1*dx2+dy1*dy2+dz1*dz2)*(x122*dx2+y122*dy2+z122*dz2)
                         -(x122*dx1+y122*dy1+z122*dz1)*(dx2*dx2+dy2*dy2+dz2*dz2))
                        /(pow(dx1*dx2+dy1*dy2+dz1*dz2,2)-(dx1*dx1+dy1*dy1+dz1*dz1)*(dx2*dx2+dy2*dy2+dz2*dz2));
                beta = (-(dx1*dx2+dy1*dy2+dz1*dz2)*(x122*dx1+y122*dy1+z122*dz1)
                        +(x122*dx2+y122*dy2+z122*dz2)*(dx1*dx1+dy1*dy1+dz1*dz1))
                       /(pow(dx1*dx2+dy1*dy2+dz1*dz2,2)-(dx1*dx1+dy1*dy1+dz1*dz1)*(dx2*dx2+dy2*dy2+dz2*dz2));
                // check alpha, beta
                if (alpha < 0.) {
                    alpha = 0.;
                }
                if (alpha > 1.0) {
                    alpha = 1.0;
                }
                if (beta < 0.) {
                    beta = 0.;
                }
                if (beta > 1.0) {
                    beta = 1.0;
                }
                // check gap
                double X1[3];  // shortest distance point on edge 1
                double X2[3];  // shortest distance point on edge 2
                double X12[3];  // shortest vector from edge1 to edge2
                double gap;
                for (int j = 0; j < 3; j++) {
                    X1[j] = alpha * vertex11->position_[j] + (1.0-alpha) * vertex12->position_[j];
                    X2[j] = beta * node21->position_[j] + (1.0-beta) * node22->position_[j];
                }
                for (int j = 0; j < 3; j++) {
                    X12[j] = X2[j] - X1[j];
                }
                gap = sqrt(X12[0]*X12[0] + X12[1]*X12[1] + X12[2]*X12[2]);
                if (gap > rc_) {
                    continue;
                }

                ETEPair *eTEPair = new ETEPair(ni, nj, edge);
                eTEPairs_.push_back(eTEPair);
            }
        }
    }

    return 0;
}

int Contact::updateForces() {
    // reset slaveNodes/masterNodes contactForce_
    for (auto node : run_->nodes_) {
        for (int m = 0; m < 3; m++) {
            node->contactForce_[m] = 0.;
        }
    }
    for (auto polygon : run_->polygons_) {
        for (int m = 0; m < 3; m++) {
            polygon->contactForce_[m] = 0.;
        }
    }
    for (auto polygon : run_->polygons_) {
        for (auto masterFace: polygon->masterFaces_) {
            for (int m = 0; m < 3; m++) {
                masterFace->contactForce_[m] = 0.;
            }
        }
    }
    for (auto vertex : run_->vertices_) {
        for (int m = 0; m < 3; m++) {
            vertex->contactForce_[m] = 0.;
        }
    }

    // update forces for each nTFPair
    for (auto nTFPair : nTFPairs_) {
        Node *node = nTFPair->slave_;
        MasterFace *masterFace = nTFPair->master_;
        Polygon * polygon = masterFace->polygon_;
        Vertex * v1 = masterFace->v1_;
        Vertex * v2 = masterFace->v2_;
        double X[3];
        double a1[3];
        double a2[3];
        for (int m = 0; m < 3; m++) {
            X[m] = node->position_[m] - polygon->center_[m];
            a1[m] = v1->position_[m] - polygon->center_[m];
            a2[m] = v2->position_[m] - polygon->center_[m];
        }
        run_->box_->resetDistance(X);
        run_->box_->resetDistance(a1);
        run_->box_->resetDistance(a2);
        double Xa1 = 0., Xa2 = 0., a11 = 0., a12 = 0., a22 = 0.;
        for (int m = 0; m < 3; m++) {
            Xa1 += X[m] * a1[m];
            Xa2 += X[m] * a2[m];
            a11 += a1[m] * a1[m];
            a12 += a1[m] * a2[m];
            a22 += a2[m] * a2[m];
        }
        double e1, e2;
        double de = a12 * a12 - a11 * a22;
        e1 = (a12 * Xa2 - a22 * Xa1) / de;
        e2 = (a12 * Xa1 - a11 * Xa2) / de;
        double tol = 1e-6;
        // check e1, e2
        if (e1 + tol < 0. || e2 + tol < 0. || e1 + e2 > 1.0 + tol) {
            continue;
        }
        // check gap
        double X12[3];  // vector from projection point to slave
        double gap;
        for (int m = 0; m < 3; m++) {
            X12[m] = X[m] - e1 * a1[m] - e2 * a2[m];
        }
        gap = sqrt(X12[0]*X12[0] + X12[1]*X12[1] + X12[2]*X12[2]);
        if (gap > rc_) {
            continue;
        }
        double Ft = dVrc_ - DV(gap);
//        Ft *= 10.;
        for (int m = 0; m < 3; m++) {
            node->contactForce_[m] = node->contactForce_[m] + Ft / gap * X12[m];
            polygon->contactForce_[m] = polygon->contactForce_[m] - (1.0 - e1 - e2) * Ft / gap * X12[m];
            v1->contactForce_[m] = v1->contactForce_[m] - e1 * Ft / gap * X12[m];
            v2->contactForce_[m] = v2->contactForce_[m] - e2 * Ft / gap * X12[m];
        }
    }

    for (auto polygon : run_->boundaryPolygons_) {
        if (polygon == nullptr) {
            continue;
        }
        if (std::find(run_->polygons_.begin(), run_->polygons_.end(), polygon) == run_->polygons_.end()) {
            continue;
        }
        // redistribute polygon center interfaceForces back to vertices
        double sum_l = 0.;
        for (auto edge: polygon->edges_) {
            if (edge == nullptr) {
                continue;
            }
            if (std::find(run_->edges_.begin(), run_->edges_.end(), edge) == run_->edges_.end()) {
                continue;
            }
            sum_l += edge->length_;
        }
        if (sum_l <= 0.) {
            continue;
        }
        for (auto edge: polygon->edges_) {
            if (edge == nullptr) {
                continue;
            }
            if (std::find(run_->edges_.begin(), run_->edges_.end(), edge) == run_->edges_.end()) {
                continue;
            }
            if (edge->vertices_.size() < 2) {
                continue;
            }
            double weight = edge->length_ / sum_l;
            for (auto vertex: edge->vertices_) {
                if (vertex == nullptr) {
                    continue;
                }
                for (int m = 0; m < 3; m++) {
                    vertex->contactForce_[m] = vertex->contactForce_[m] + 0.5 * weight * polygon->contactForce_[m];
                }
            }
        }
    }

    // update forces for each eTEPair
    for (auto eTEPair : eTEPairs_) {
        Edge *edge = eTEPair->master_;
        Node *node21 = eTEPair->slaveNode1_;
        Node *node22 = eTEPair->slaveNode2_;
        Vertex * vertex11 = edge->vertices_[0];
        Vertex * vertex12 = edge->vertices_[1];
        double dxyz1[3], dxyz2[3], dxyz3[3];
        double dx1, dy1, dz1, dx2, dy2, dz2;
        double x122, y122, z122;
        double alpha, beta;
        dxyz1[0] = vertex12->position_[0] - vertex11->position_[0];
        dxyz1[1] = vertex12->position_[1] - vertex11->position_[1];
        dxyz1[2] = vertex12->position_[2] - vertex11->position_[2];
        dxyz2[0] = node22->position_[0] - node21->position_[0];
        dxyz2[1] = node22->position_[1] - node21->position_[1];
        dxyz2[2] = node22->position_[2] - node21->position_[2];
        dxyz3[0] = vertex12->position_[0] - node22->position_[0];
        dxyz3[1] = vertex12->position_[1] - node22->position_[1];
        dxyz3[2] = vertex12->position_[2] - node22->position_[2];
        run_->box_->resetDistance(dxyz1);
        run_->box_->resetDistance(dxyz2);
        run_->box_->resetDistance(dxyz3);
        dx1 = dxyz1[0];
        dy1 = dxyz1[1];
        dz1 = dxyz1[2];
        dx2 = dxyz2[0];
        dy2 = dxyz2[1];
        dz2 = dxyz2[2];
        x122 = dxyz3[0];
        y122 = dxyz3[1];
        z122 = dxyz3[2];
        alpha = ((dx1*dx2+dy1*dy2+dz1*dz2)*(x122*dx2+y122*dy2+z122*dz2)
                 -(x122*dx1+y122*dy1+z122*dz1)*(dx2*dx2+dy2*dy2+dz2*dz2))
                /(pow(dx1*dx2+dy1*dy2+dz1*dz2,2)-(dx1*dx1+dy1*dy1+dz1*dz1)*(dx2*dx2+dy2*dy2+dz2*dz2));
        beta = (-(dx1*dx2+dy1*dy2+dz1*dz2)*(x122*dx1+y122*dy1+z122*dz1)
                +(x122*dx2+y122*dy2+z122*dz2)*(dx1*dx1+dy1*dy1+dz1*dz1))
               /(pow(dx1*dx2+dy1*dy2+dz1*dz2,2)-(dx1*dx1+dy1*dy1+dz1*dz1)*(dx2*dx2+dy2*dy2+dz2*dz2));
        // check alpha, beta
        if (alpha < 0.) {
            alpha = 0.;
        }
        if (alpha > 1.0) {
            alpha = 1.0;
        }
        if (beta < 0.) {
            beta = 0.;
        }
        if (beta > 1.0) {
            beta = 1.0;
        }
        // check gap
        double X1[3];  // shortest distance point on edge 1
        double X2[3];  // shortest distance point on edge 2
        double X12[3];  // shortest vector from edge1 to edge2
        double gap;
        for (int j = 0; j < 3; j++) {
            X1[j] = alpha * vertex11->position_[j] + (1.0-alpha) * vertex12->position_[j];
            X2[j] = beta * node21->position_[j] + (1.0-beta) * node22->position_[j];
        }
        for (int j = 0; j < 3; j++) {
            X12[j] = X2[j] - X1[j];
        }
        gap = sqrt(X12[0]*X12[0] + X12[1]*X12[1] + X12[2]*X12[2]);
        if (gap > rc_) {
            continue;
        }
        double Ft = dVrc_ - DV(gap);
        for (int j = 0; j < 3; j++) {
            node21->contactForce_[j] = node21->contactForce_[j] + beta * Ft / gap * X12[j];
            node22->contactForce_[j] = node22->contactForce_[j] + (1.0 - beta) * Ft / gap * X12[j];
            vertex11->contactForce_[j] = vertex11->contactForce_[j] - alpha * Ft / gap * X12[j];
            vertex12->contactForce_[j] = vertex12->contactForce_[j] - (1.0 - alpha) * Ft / gap * X12[j];
        }
    }

    return 0;
}

double Contact::DV(double r) {
    double exptmp = exp((-1.0) * a_ * (r - r0_));
    return D_ * ((-2.0) * a_ * pow(exptmp, 2) + 2.0 * a_ * exptmp);
}

int Contact::setMasterFaces() {
    for (auto polygon : run_->boundaryPolygons_) {
        if (polygon == nullptr) {
            continue;
        }
        if (std::find(run_->polygons_.begin(), run_->polygons_.end(), polygon) == run_->polygons_.end()) {
            continue;
        }
        for (auto masterFace : polygon->masterFaces_) {
            delete masterFace;
        }
        polygon->masterFaces_.clear();
        polygon->updateVertices();
        for (int i = 0; i < polygon->vertices_.size(); i++) {
            int j = (i + 1) % polygon->vertices_.size();
            MasterFace * masterFace = new MasterFace(run_, polygon, polygon->vertices_[i], polygon->vertices_[j]);
            polygon->masterFaces_.push_back(masterFace);
        }
    }

    return 0;
}
