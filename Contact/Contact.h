// Copyright June 2021 Tao Zhang @ Shanghai Jiao Tong University.  All Rights Reserved.
// Author: Tao Zhang @ Shanghai Jiao Tong University, zhangtao.scholar@sjtu.edu.cn
// Corresponding author: Jennifer Schwarz @ Syracuse University, jschwarz@physics.syr.edu

#ifndef CONTACT_H_INCLUDED
#define CONTACT_H_INCLUDED

class MasterFace;
class NTFPair;
class Contact;
#include <vector>
#include "../Run/Run.h"
#include "../ECM/Node.h"

class MasterFace {
public:
    Polygon * polygon_;
    Vertex * v1_;
    Vertex * v2_;
    double contactForce_[3];
    MasterFace(Run *, Polygon *, Vertex *, Vertex *);
private:
    Run * run_;
};

class NTFPair {
public:
    Node *slave_;
    MasterFace *master_;
    NTFPair(Node *, MasterFace *);
};

class ETEPair {
public:
    Node *slaveNode1_;
    Node *slaveNode2_;
    Edge *master_;
    ETEPair(Node *, Node *, Edge *);
};

class Contact {
    public:
    double rc_;
    double D_;
    double a_;
    double r0_;
    double dVrc_;
    std::vector<NTFPair *> nTFPairs_;
    std::vector<ETEPair *> eTEPairs_;

    explicit Contact(Run *);
    double  DV(double);
    int updateNTFPairs();
    int updateETEPairs();
    int updateForces();
    int setMasterFaces();
private:
    Run * run_;
};

#endif
