/* ---------------------------------------------------------------------------------
 * Copyright 2021-2022 Tao Zhang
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
#include <algorithm>
#include <cmath>
#include <chrono>
#include <unordered_map>
#include <random>
#include "Run.h"
#include "Surrogate.h"
#include <map>
#include <vector>

using namespace std;

Run::Run() {
    mu_ = 1.0;
    kB_ = 1.0;
    NCell_ = 512;
    useSurrogate_ = false;
    surrogate_ = nullptr;
}
struct pair_hash {
    template <class T1, class T2>
    std::size_t operator() (const std::pair<T1, T2>& p) const {
        auto h1 = std::hash<T1>{}(p.first);
        auto h2 = std::hash<T2>{}(p.second);
        return h1 ^ h2;
    }
};

// ========== THREAD BUFFER MANAGEMENT ==========

int Run::initializeThreadBuffers() {
    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif
    
    size_t nv = vertices_.size();
    size_t nn = nodes_.size();
    size_t np = polygons_.size();
    
    threadVolumeForces_.assign(nthreads, std::vector<std::array<double, 3>>(nv, {0., 0., 0.}));
    threadInterfaceForces_.assign(nthreads, std::vector<std::array<double, 3>>(nv, {0., 0., 0.}));
    threadLinkVertexForces_.assign(nthreads, std::vector<std::array<double, 3>>(nv, {0., 0., 0.}));
    threadLinkNodeForces_.assign(nthreads, std::vector<std::array<double, 3>>(nn, {0., 0., 0.}));
    threadPolygonTensions_.assign(nthreads, std::vector<std::array<double, 2>>(np, {0., 0.}));
    
    return 0;
}

int Run::rebuildIndexMaps() {
    for (size_t i = 0; i < vertices_.size(); i++) {
        vertices_[i]->index_ = i;
    }
    for (size_t i = 0; i < nodes_.size(); i++) {
        nodes_[i]->index_ = i;
    }
    for (size_t i = 0; i < polygons_.size(); i++) {
        polygons_[i]->index_ = i;
    }
    return 0;
}

int Run::reduceVolumeForces() {
    for (size_t v = 0; v < vertices_.size(); v++) {
        for (int m = 0; m < 3; m++) {
            double sum = 0.0;
            for (auto& buf : threadVolumeForces_) {
                sum += buf[v][m];
            }
            vertices_[v]->volumeForce_[m] += sum;
        }
    }
    return 0;
}

int Run::reduceInterfaceForces() {
    for (size_t v = 0; v < vertices_.size(); v++) {
        for (int m = 0; m < 3; m++) {
            double sum = 0.0;
            for (auto& buf : threadInterfaceForces_) {
                sum += buf[v][m];
            }
            vertices_[v]->interfaceForce_[m] += sum;
        }
    }
    return 0;
}

int Run::reduceLinkForces() {
    for (size_t v = 0; v < vertices_.size(); v++) {
        for (int m = 0; m < 3; m++) {
            double sum = 0.0;
            for (auto& buf : threadLinkVertexForces_) {
                sum += buf[v][m];
            }
            vertices_[v]->linkForce_[m] += sum;
        }
    }
    for (size_t n = 0; n < nodes_.size(); n++) {
        for (int m = 0; m < 3; m++) {
            double sum = 0.0;
            for (auto& buf : threadLinkNodeForces_) {
                sum += buf[n][m];
            }
            nodes_[n]->linkForce_[m] += sum;
        }
    }
    return 0;
}

int Run::reducePolygonTensions() {
    for (size_t p = 0; p < polygons_.size(); p++) {
        double sumT = 0.0;
        double sumET = 0.0;
        for (auto& buf : threadPolygonTensions_) {
            sumT += buf[p][0];
            sumET += buf[p][1];
        }
        polygons_[p]->tension_ += sumT;
        polygons_[p]->emptyTension_ += sumET;
    }
    return 0;
}

// ==============================================

int     Run::FiberCellInteraction(){
    // initialize folder, delete topoShear.txt, ECMtopoShear.txt, 000001FiberEnergy5.txt in the folder
    std::remove("topoShear.txt");
    std::remove("ECMtopoShear.txt");
    std::remove("000001FiberEnergy5.txt");
    std::remove("000001FiberEnergy5.8.txt");
    // clean up old AI dataset CSVs
    for (int i = 0; i < 100; i++) {
        stringstream oldcsv;
        oldcsv << "cell_state_shear_" << setw(2) << setfill('0') << i << ".csv";
        std::remove(oldcsv.str().c_str());
    }
    // this function is used to simulate the interaction between the fiber and the cell collective
    // halfwidth_ is the half width of the fibers
    halfwidth_ = box_->size2_[0] / 2.0 - 1;
    // they are used to dump the information, especially the title
    dumpflag1=true;
    dumpflag2=true;
    dumpflag3=true;
    dumpflag4=true;
    dumpflag5=true;
    dumpflag6=true;
    dumpflag7=true;
    dumpflag8=true;
    dumpflag9=true;
    dumpflag10=true;
    dumpflag11=true;
    dumpflag12=true;

    initialflag=false;
    //
    iter=0;
    count_shear=0;
    count_reconnect_ = 0;
    count_dump_ = 0;
    count_log_ = 0;
    simulation_time_ = t_start_;
    aimLength = 0.2;
    // Open a file to store terminal information
    std::ofstream outFile("terminal_output.txt");
    if (!outFile.is_open()) {
        std::cerr << "Error opening output file" << std::endl;
        return 1;
    }

    // Redirect stdout and stderr to the file
    std::streambuf *coutbuf = std::cout.rdbuf();
    std::streambuf *cerrbuf = std::cerr.rdbuf();
    std::cout.rdbuf(outFile.rdbuf());
    std::cerr.rdbuf(outFile.rdbuf());

    std::cout<<"------------------FiberCellInteraction Start----------------"<<std::endl;
    //initialize the fiber, cell structure and links

    overdampedMotion();
    // initializeNeighbors();
    while (count_shear<21){
        // use FIRE to minimize the force
        Energyminimize();
        if (count_shear==1){initializeNeighbors();}

        record();
        dumpTopoShear();
        dumpECMtopoShear();
        dumpFiberEnergy();

        // Dump cell state for AI/ML pipeline
        dumpCellStateCSV(count_shear);

        // AI surrogate: predict next equilibrium displacement from current state
        // and apply it to vertices as a warm-start before the next shear/FIRE cycle.
        if (useSurrogate_ && surrogate_ && count_shear < 20) {
            surrogate_->predictAndApply(this);
        }

        // when the system reach equilibrium, shear the system for once
        shearing(halfwidth_);
        count_shear++;        
    }
    std::cout<<"FiberCellInteraction Complete"<<std::endl;

    std::cout.rdbuf(coutbuf);
    std::cerr.rdbuf(cerrbuf);

    // Close the file
    outFile.close();
    return 0;

}

int     Run::Energyminimize () {
    std::cout<<"------------------FIREminimize Start " << count_shear << " shear ----------------" << std::endl;
    // this modified FIRE algorithm is used to minimize the force
    // we got two system: cell collective and fiber network, to balance both of them,
    // we use two different equilibrium conditions and balance fiber networks first by limiting the time interval
    // then remove limitation of time interval and balance the cell collective 
    

    bool   initialStructureMoidified=true;
    FIRE_dtmax=0.015;
    // Simulation parameters
    double t_roundError = 0.01*dt_;
    auto start = chrono::steady_clock::now();
    bool Energy_Equilibrium_flag=false;
    shrinkFlag = false;

    // FIRE parameters
    double FIRE_finc = 1.01;
    double FIRE_fdec = 0.5;
    double FIRE_acoef0 = 0.1;
    double FIRE_acoef = 0.1;
    double FIRE_falpha = 0.99;
    // FIRE_dtmax = 0.005; FIRE_dtmax is defined in Conf
    double FIRE_dtmin = 0.0005;
    double FIRE_dt = 0.0005;
    fiber_force_min = 1e1;
    cell_force_min = 1e1;
    double force_record = 1e1;
    int Fiber_equilibrium_count = 0;
    int FIRE_n_since_positive = 0;
    bool Fiber_Equilibrium_flag=false;

    ff=0.;
    vv=0.;
    Fiber_ff=0.;
    Fiber_vv=0.;
//  Cell collective parameters
    mass=1;
    bool reconnectionflag=true;
  
    int reconnection_iteration_=1000;
    int count=0;
    bool RunOnce=true;
    count_links_update=0;

    bool restrictflag=true;
    innerSize=0;
    bool vibrationflag=false;
    double lastEnergy= 1;
    double presentEnergy = 0;
    for (auto vertex: vertices_){
        if (vertex->type_!=0){
            innerSize++;
        }
    }
    printf("innerSize: %d\n",innerSize);

    // Initialize parallel buffers and index maps
    rebuildIndexMaps();
    initializeThreadBuffers();

    for (auto vertex : vertices_){
        for (int m = 0; m < 3; m++){
            vertex->velocity_[m] = 0;
        }
    }
    for (auto node : nodes_){
        for (int m = 0; m < 3; m++){
            node->velocity_[m] = 0;
        }
    }
    printf("\nSimulation Start ...\n");
    printf("Real time elapsed: Rte\n");
    printf("Time        ");
    printf("Rte         ");
    printf("Volume      ");
    printf("I->H        ");
    printf("H->I        ");
    printf("Links       ");
    printf("E_volume    ");
    printf("E_interface ");
    printf("Energy      ");
    printf("Cell_sum_|V|^2   ");
    printf("Cell_sum_|F|^2   ");
    printf("Fiber Sum |F|^2  ");
    printf("link_sum |F|^2   ");
    printf("iteration      ");
    printf("linker updates ");
    printf("PresentEnergy  ");
    printf("\n");
    while (Energy_Equilibrium_flag == false || shrinkFlag == true) {

        // avoid cell reconnection error for large time step
        if(count % 1000 == 0){
            presentEnergy =  fiberElasticity_->stretchEnergy_ + fiberElasticity_->bendEnergy_;  
            if (abs(presentEnergy-lastEnergy) < 1e-5){
                Energy_Equilibrium_flag=true;}
            else if (abs(presentEnergy-lastEnergy) / lastEnergy < 1e-3){
                Energy_Equilibrium_flag=true;}
            else{
                Energy_Equilibrium_flag=false;}            
            lastEnergy = presentEnergy;  
        }  
        // update geometry information
        updateGeoinfo();
        updateEdgePolygon();
        // update volumeForces
        volume_->updateForces();
        // update interfaceForces
        interface_->updateForces();
        //update ECM forces
        fiberElasticity_->updateForces();
        fiberLink_->updateForces();
        // contact_->updateForces();
        //update velocity
        FIREupdateNodesVelocity(FIRE_dt);
        FIREupdateVerticesVelocity(FIRE_dt);   

        doc2();
        // record min forces pair
        if (Fiber_ff+realforce<force_record){
            fiber_force_min=Fiber_ff;
            cell_force_min=realforce;
            force_record=Fiber_ff+realforce;
        }
        // update energy
        volume_->updateEnergy();
        interface_->updateEnergy();
        fiberElasticity_->updateEnergy();
        fiberLink_->updateEnergy();
        // log to screen
        if (simulation_time_ - t_start_ + t_roundError  > count_log_ * log_period_) {
            printf("%-12.2f%-12.3f%-12.3f%-12ld%-12ld%-12ld%-12.6f%-12.6f%-12.6f%-12.6f%-19.9f%-19.9f%-19.9f%-19.9f%-14d%-14d%-19.9f\n", simulation_time_,
                   (chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - start).count())/1.0e6,
                   volume_->totalVolume_,
                   reconnection_->count_IH_,
                   reconnection_->count_HI_,
                   links_.size(),
                   volume_->energy_,
                   interface_->energy_,
                   volume_->energy_+interface_->energy_,
                   cell_vv,
                   sqrt(cell_ff/3/vertices_.size()),
                   sqrt(Fiber_ff/3/nodes_.size()),
                   link_length,
                   link_ff,
                   iter,
                   count_links_update,
                   presentEnergy
                   );
            printf("shrinking: %d\n",shrinkFlag);
            // printf("dtmin: %-10.8f",Cell_dtmin); printf(" dtmax: %-10.8f",Cell_dtmax);
            printf("Shear count: %d\n",count_shear);
            // printf("contact pairs: %d %d\n", contact_->nTFPairs_.size(), contact_->eTEPairs_.size());

            count_cell_power=0;
            //change power function
            start = chrono::steady_clock::now();
            reconnection_->count_IH_ = 0;
            reconnection_->count_HI_ = 0;
            count_log_++;           
            count_links_update =0;
            int count=0;
        }
        // dump info with time as x-axis
        if(iter%2000==0){dumpForce();}
        if (simulation_time_ - t_start_ + t_roundError > count_dump_ * dump_period_) {
            if (simulation_time_ > (-0.01)*dt_) {
                dumpEnergy();
                // dumpConfigurationVtk();
            }
            count_dump_++;
        }

        // FIRE algorithm
        if (FIRE_power>0){
            FIRE_n_since_positive += 1;
            // FIRE parameter adjustments if power has been positive for the last 5 steps
            if (FIRE_n_since_positive>5){
                FIRE_dt = std::min(FIRE_dt * FIRE_finc,FIRE_dtmax);
                FIRE_acoef *= FIRE_falpha;
                FIRE_n_since_positive = 0;
            }
            if (ff==0)
            {
                force_multiple = 0;
            }
            else
            {            
                 force_multiple = sqrt(vv / ff);  
            }           
            for (auto node: nodes_){
                for (int m = 0; m < 3; m++){
                    double f_m = node->stretchForce_[m] 
                        + node->bendForce_[m]+node->linkForce_[m] ;
                    node->velocity_[m] = (1 - FIRE_acoef) * node->velocity_[m] 
                        + force_multiple * FIRE_acoef * f_m;
                }
            }
            for (auto vertex: vertices_){
                for (int m = 0; m < 3; m++){
                    double f_m = vertex->volumeForce_[m] 
                        + vertex->interfaceForce_[m]+vertex->linkForce_[m];                     
                        vertex->velocity_[m] = (1 - FIRE_acoef) * vertex->velocity_[m] 
                        + force_multiple * FIRE_acoef * f_m;
                }
            }
        }
        // If power is negative, we reduce the time step and reset the velocities to 0.
        else{
            FIRE_n_since_positive=0;
            FIRE_acoef=FIRE_acoef0;
            FIRE_dt*=FIRE_fdec;
            for (auto node: nodes_){
                for (int m = 0; m < 3; m++){
                    node->velocity_[m] = 0;
                }
            }
            for (auto vertex: vertices_){
                for (int m = 0; m < 3; m++){
                    vertex->velocity_[m] = 0;
                }
            }
        }   

        //when velovity set to zero, we don't need to update the position or it may cause the position to be wrong.              
        FIREupdateNodesPosition(FIRE_dt);  
        FIREupdateVerticesPosition(FIRE_dt, iter);     

        // run reconnection event and update links
        if(reconnectionflag && shrinkFlag){
            if (iter % reconnection_iteration_ == 0) {
                reconnection_->start();
                rebuildIndexMaps();
                initializeThreadBuffers();
                count_reconnect_++;
                // boundaryPolygons_.clear();
                // for (auto polygon : polygons_) {
                //     if (polygon->type_ == 2) {
                //         boundaryPolygons_.push_back(polygon);
                //     }
                // }
                // boundaryEdges_.clear();
                // for (auto polygon : boundaryPolygons_) {
                //     for (auto edge : polygon->edges_) {
                //         if (std::find(boundaryEdges_.begin(), boundaryEdges_.end(), edge) == boundaryEdges_.end()) {
                //             boundaryEdges_.push_back(edge);
                //         }
                //     }
                // }
        //             if (simulation_time_ > (-0.01)*dt_) {
        //                 contact_->updateNTFPairs();
        // //                contact_->updateETEPairs();
        //             }
            }
        }
        if (iter % 100 == 0){
            checkLinks();
        }
        shrinkLinks();
        simulation_time_ += dt_;
        count++;
        iter++;
    }
    return 0;
}

int     Run::overdampedMotion() {
    double t_roundError = 0.01*dt_;
    auto start = chrono::steady_clock::now();
    bool RunOnce=true;
    innerSize=0;
    for (auto vertex: vertices_){
        if (vertex->type_!=0){
            innerSize++;
        }
    }
    setFixedNodes(halfwidth_);

    // Initialize parallel buffers and index maps
    rebuildIndexMaps();
    initializeThreadBuffers();

    printf("\nStarting overdamped motion...\n");
    printf("Real time elapsed: Rte\n\n");
    printf("Time        ");
    printf("Rte         ");
    printf("Volume      ");
    printf("I->H        ");
    printf("H->I        ");
    printf("E_volume    ");
    printf("E_interface ");
    printf("Energy      ");
    printf("F_rms       \n");

    while (simulation_time_ < t_end_ + t_roundError) {
        // update geometry information
        updateGeoinfo();
        // update volumeForces
        volume_->updateForces();
        // update interfaceForces
        interface_->updateForces();

        fiberElasticity_->updateForces();
        fiberLink_->updateForces();
        // contact_->updateForces();
        // update velocities
        updateVerticesVelocity();
        updateNodesVelocity();
        // calculate the power and other force, velocity projections
        doc();
        // log to screen
        if (simulation_time_ - t_start_ + t_roundError  > count_log_ * 1000*dt_) {
            volume_->updateEnergy();
            interface_->updateEnergy();
            printf("%-12.2f%-12.3f%-12.3f%-12ld%-12ld%-12.6f%-12.6f%-12.6f%-12.6f%-12.6f\n", simulation_time_,
                   (chrono::duration_cast<chrono::microseconds>(chrono::steady_clock::now() - start).count())/1.0e6,
                   volume_->totalVolume_,
                   reconnection_->count_IH_,
                   reconnection_->count_HI_,
                   volume_->energy_,
                   interface_->energy_,
                   volume_->energy_+interface_->energy_,
                   sqrt(ff/(3*vertices_.size())),
                   link_ff);
            // if (reconnection_->count_IH_ == 0 && reconnection_->count_HI_ == 0 && simulation_time_ > dt_) {
            //     cout << "\n   Zero reconnections since the previous log dump.\n";
            //     cout << "   Terminating overdamped motion and proceeding to FIRE minimization.\n";
            //     return 0;
            // }
            
            start = chrono::steady_clock::now();
            reconnection_->count_IH_ = 0;
            reconnection_->count_HI_ = 0;
            count_log_++;
        }
        // dump
        if (simulation_time_ - t_start_ + t_roundError > count_dump_ * dump_period_) {
            if (simulation_time_ > (-0.01)*dt_) {
                dumpForce();
            }
            // count_dump_++;
        }
        if (simulation_time_ - t_start_ + t_roundError > count_dump_ * dump_period_) {
            if (simulation_time_ > (-0.01)*dt_) {
                // dumpTopo();
                // dumpCellCenter();
                // dumpCellShapeIndex();
                // dumpCellVolume();
                // dumpReconnection();
                // dumpConfigurationVtk();
                dumpForce();

            }
            count_dump_++;
        }

        // Euler dynamics
        updateVerticesPosition();
        updateNodesPosition();

        // reconnect
        
        if (simulation_time_ - t_start_ + t_roundError > count_reconnect_ * dtr_) {
            reconnection_->start();
            rebuildIndexMaps();
            initializeThreadBuffers();
    //         boundaryPolygons_.clear();
    //         for (auto polygon : polygons_) {
    //             if (polygon->type_ == 2) {
    //                 boundaryPolygons_.push_back(polygon);
    //             }
    //         }
    //         boundaryEdges_.clear();
    //         for (auto polygon : boundaryPolygons_) {
    //             for (auto edge : polygon->edges_) {
    //                 if (std::find(boundaryEdges_.begin(), boundaryEdges_.end(), edge) == boundaryEdges_.end()) {
    //                     boundaryEdges_.push_back(edge);
    //                 }
    //             }
    //         }
    //             if (simulation_time_ > (-0.01)*dt_) {
    //                 contact_->updateNTFPairs();
    // //                contact_->updateETEPairs();
    //             }
            count_reconnect_++;
                checkLinks();
        }

        simulation_time_ += dt_;
    }
    std::cout<<"Overdamped Motion Complete"<<std::endl;

    return 0;
}

int     Run::initializeNeighbors(){
    for (auto cell :cells_){
        cell->InitialNeighbors_.clear();
    }
    for (auto polygon : polygons_){
        if (polygon->type_!=1){
            continue;
        }
        if (polygon->cells_.size()<2){
            continue;
        }
        polygon->cells_[0]->InitialNeighbors_.push_back(polygon->cells_[1]);
        polygon->cells_[1]->InitialNeighbors_.push_back(polygon->cells_[0]);
    }
    printf("initialize Neighbors\n");
    initialflag=true;
    return 0;
}

int     Run::dumpShearCondition(){
    stringstream filename;
    filename << "000000ShearCondition"<<interface_->s0_<<".txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (dumpflag5 ){out<< "Time  "<< "ShearCondition1" <<" ShearCondition2"<<" countshear"<< endl;  dumpflag5=false;}
    out <<  left<<setw(12)<< simulation_time_ ;
    out<< "  "<<setw(12) << sqrt(Fiber_vv/3/nodes_.size()) ;
    out<< "  "<<setw(12) << sqrt(cell_vv/3/vertices_.size()) ;
    out<< "  "<<setw(12) << count_shear << endl;
    out.close();
    return 0;
}

int     Run::shrinkLinks() {
    // this function is used to shrink the links
    // if the distance between two nodes is larger than the length of the link, we shrink the link
    double decay_factor = 0.99;
    bool shrinkedAny = false;
    for (auto link : links_) {
        if (link->l0_ > aimLength + 0.01) {
            double dx[3];
            dx[0] = link->node_->position_[0] - link->polygon_->center_[0];
            dx[1] = link->node_->position_[1] - link->polygon_->center_[1];
            dx[2] = link->node_->position_[2] - link->polygon_->center_[2];
            double dist = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
            if (abs(dist - link->l0_) > 0.2) {
                continue;
            }
            link->l0_ = aimLength + (link->l0_ - aimLength) * decay_factor;
            shrinkedAny = true;
        }
    }
    shrinkFlag = shrinkedAny;
    return 0;
}

int     Run::checkLinks() {
    updateGeoinfo();
    updateVertexCells();
    updateEdgeCells();
    updatePolygonCells();
    updateVertexEdges();
    updateEdgePolygon();

    volume_->updatePolygonDirections();
    updateEmptyCells();

    std::vector<Link *> tmpLinks = links_;
    links_.clear();
    std::vector<Node *> freeNodes;
    for (auto link : tmpLinks) {
        Polygon * polygon = link->polygon_;
        Node * node = link->node_;
        if (polygon->id_ > 0) {
            if (polygon->checkShape()) {
                links_.push_back(link);
            } else {
                polygon->link_ = false;
                node->alreadylinked_=false;
                for (auto cell : polygon->cells_) {
                    if (cell->type_ > 0) {
                        cell->link_ = false;
                    }
                }
                delete link;
                freeNodes.push_back(node);
            }
        } else {
            delete link;
            freeNodes.push_back(node);
        }
    }
    if (links_.size()>=fiberLink_->N_){
        return 0;
    }
    std::vector<Node*> boundaryNodes_;
    for (auto node :nodes_){
        if (node->alreadylinked_==true){
            continue;
        }
        if (node->link_){
            boundaryNodes_.push_back(node);
        }
    }
    std::default_random_engine generator(std::random_device{}());
    std::shuffle(boundaryNodes_.begin(), boundaryNodes_.end(), generator);
    freeNodes.insert(freeNodes.end(), boundaryNodes_.begin(), boundaryNodes_.end());
    boundaryPolygons_.clear();
    for (auto polygon : polygons_) {
        if (polygon->type_ == 2) {
            boundaryPolygons_.push_back(polygon);
        }
    }
    // add pairs of polygon and free node
    std::map<pair<Node*,Polygon*>,double> linkMap_;
    for (auto node : boundaryNodes_) {
        double minDist = 2;
        // if (node->alreadylinked_){
        //     continue;
        // }
        Polygon * pairPolygon = NULL;
        for (auto polygon : boundaryPolygons_) {
            if (polygon->link_) {
                continue;
            }
            if (!polygon->checkShape()) {
                continue;
            }
            bool skipFlag = false;
            for (auto cell : polygon->cells_) {
                if (cell->type_ > 0 && cell->link_) {
                    skipFlag = true;
                    break;
                }
            }
            if (skipFlag) {
                continue;
            }
            polygon->updateCenter();
            polygon->updateArea();
            if (polygon->area_ < fiberLink_->minArea_) {
                continue;
            }
            double dx[3];
            dx[0] = node->position_[0] - polygon->center_[0];
            dx[1] = node->position_[1] - polygon->center_[1];
            dx[2] = node->position_[2] - polygon->center_[2];
        //    box_->resetDistance(dx);
            double dist = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
            if (dist > 3.) {
                continue;
            }
            if (dist < minDist) {
                minDist = dist;
                pairPolygon = polygon;
            }
        }
        linkMap_[make_pair(node,pairPolygon)]=minDist;
    }
    // sort the linkMap by second's value
    // std::sort(linkMap_.begin(), linkMap_.end(), [](const pair<Node*,Polygon*> &a, const pair<Node*,Polygon*> &b) {
    //     return a.second < b.second;
    // });
    std::vector<std::pair<std::pair<Node*, Polygon*>, double>> vec(linkMap_.begin(), linkMap_.end());
    sort(vec.begin(), vec.end(), [](const std::pair<std::pair<Node*, Polygon*>, double> &a, const std::pair<std::pair<Node*, Polygon*>, double> &b) {
        return a.second < b.second;
    });
    for (auto link : vec) {
        Node * node = link.first.first;
        Polygon * pairPolygon = link.first.second;
        if (pairPolygon != NULL) {
            if (node->alreadylinked_) {
                continue;
            }
            if (pairPolygon->link_) {
                continue;
            }
            bool skipFlag = false;
            for (auto cell : pairPolygon->cells_) {
                if (cell->type_ > 0 && cell->link_) {
                    skipFlag = true;
                    break;
                }
            }
            if (skipFlag) {
                continue;
            }
            Link * link = new Link(this, pairPolygon, node);
            link->l0_ = linkMap_[make_pair(node,pairPolygon)];
            links_.push_back(link);
            count_links_update++;
            node->alreadylinked_=true;
            pairPolygon->link_ = true;
            for (auto cell : pairPolygon->cells_) {
                if (cell->type_ > 0) {
                    cell->link_ = true;
                }
            }
            // printf("link number: %d\n", countNode);
            if(links_.size() >= fiberLink_->N_) {
                break;
            }
        }
    }
    return 0;
}

int     Run::doc(){
    cell_ff=0.0;
    cell_power=0.0;
    cell_vv=0.0;
    CellMaxForce_=0.0;
    FiberMaxForce_=0.0;
    MaxVelocity_=0.0;

    double f_m;
    double v_m;

    ff=0.0;
    FIRE_power=0.0;
    vv=0.0;
    Fiber_ff=0.0;
    Fiber_power=0.0;
    Fiber_vv=0.0;
    // include all the nodes
    for (auto node : nodes_) {
        if (node->fixed_) {
            continue;
        }
        f_m=0.0;
        v_m=0.0;
        for (int m = 0; m < 3; m++) {
            f_m = node->stretchForce_[m] + node->bendForce_[m] + node->linkForce_[m];
            v_m = node->velocity_[m];
            Fiber_ff += f_m * f_m;
            Fiber_power += f_m * v_m;
            Fiber_vv += v_m * v_m;

            ff += f_m * f_m;
            FIRE_power += f_m * v_m;
            vv += v_m * v_m;
            }
        // FiberMaxForce_=max(FiberMaxForce_,FIRE_ff);
    }
    link_ff=0.0;
    for(auto node : nodes_){
        f_m=0.0;
        for(int m=0;m<3;m++){
            f_m=node->linkForce_[m];
            link_ff+=f_m*f_m;
        }
    }
    // include all the vertices
    for (auto vertex : vertices_) {
        vertex->significant_=false;
        f_m=0.0;
        v_m=0.0;
        for (int m = 0; m < 3; m++) {
            f_m = vertex->volumeForce_[m] + vertex->interfaceForce_[m]+vertex->linkForce_[m];
            v_m = vertex->velocity_[m];     

            cell_ff += f_m * f_m;
            cell_power += f_m * v_m;
            cell_vv += v_m * v_m;

            ff += f_m * f_m;
            FIRE_power += f_m * v_m;
            vv += v_m * v_m;
        }
    }
    if (FIRE_power<0.0)
    {
        count_cell_power++;
    }
    // this is used to statistics the force of the true cells
    realforce=0.0;
    for (auto vertex : vertices_) {
        if (vertex->type_!=4){
            continue;
        }
        double fm=0.0;
        double fm2=0.0;
        for (int m = 0; m < 3; m++) {
            fm = vertex->volumeForce_[m] + vertex->interfaceForce_[m]+vertex->linkForce_[m];
            realforce += fm*fm;
            fm2+=fm*fm;
        }
        // if (fm2>1e-7){
        //     vertex->significant_=true;
        // }
        // else{
        //     vertex->significant_=false;
        // }
        CellMaxForce_=max(CellMaxForce_,fm2);
        if (fm2==CellMaxForce_){
            MaxVertex=vertex;
        }

    }


    return 0;
}

int     Run::doc2(){
    cell_ff=0.0;
    cell_power=0.0;
    cell_vv=0.0;
    CellMaxForce_=0.0;
    FiberMaxForce_=0.0;
    MaxVelocity_=0.0;

    ff=0.0;
    FIRE_power=0.0;
    vv=0.0;
    Fiber_ff=0.0;
    Fiber_power=0.0;
    Fiber_vv=0.0;

    // ========== PARALLEL NODE STATISTICS ==========
    #pragma omp parallel for reduction(+:Fiber_ff, Fiber_power, Fiber_vv, ff, FIRE_power, vv)
    for (size_t i = 0; i < nodes_.size(); i++) {
        Node* node = nodes_[i];
        if (node->fixed_) {
            continue;
        }
        double f_m = 0.0;
        double v_m = 0.0;
        for (int m = 0; m < 3; m++) {
            f_m = node->stretchForce_[m] + node->bendForce_[m] + node->linkForce_[m];
            v_m = node->velocity_[m];
            Fiber_ff += f_m * f_m;
            Fiber_power += f_m * v_m;
            Fiber_vv += v_m * v_m;
            ff += f_m * f_m;
            FIRE_power += f_m * v_m;
            vv += v_m * v_m;
        }
    }
    // ==============================================

    // ========== PARALLEL LINK FORCE STATISTICS ==========
    link_ff=0.0;
    #pragma omp parallel for reduction(+:link_ff)
    for (size_t i = 0; i < nodes_.size(); i++) {
        double f_m = 0.0;
        for (int m = 0; m < 3; m++) {
            f_m = nodes_[i]->linkForce_[m];
            link_ff += f_m * f_m;
        }
    }
    // ====================================================

    // ========== PARALLEL LINK LENGTH ==========
    double length=0.0;
    #pragma omp parallel for reduction(+:length)
    for (size_t i = 0; i < links_.size(); i++){
        Link* link = links_[i];
        double dx[3];
        for (int m = 0; m < 3; m++) {
            dx[m] = link->node_->position_[m] - link->polygon_->center_[m];
        }
        double dist = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
        length += dist;
    }
    link_length = length / links_.size();
    // ==========================================

    // ========== PARALLEL VERTEX STATISTICS ==========
    #pragma omp parallel for reduction(+:cell_ff, cell_power, cell_vv, ff, FIRE_power, vv)
    for (size_t i = 0; i < vertices_.size(); i++) {
        Vertex* vertex = vertices_[i];
        if (vertex->type_ == 0) {
            continue;
        }
        vertex->significant_ = false;
        double f_m = 0.0;
        double v_m = 0.0;
        for (int m = 0; m < 3; m++) {
            f_m = vertex->volumeForce_[m] + vertex->interfaceForce_[m] + vertex->linkForce_[m];
            v_m = vertex->velocity_[m];
            cell_ff += f_m * f_m;
            cell_power += f_m * v_m;
            cell_vv += v_m * v_m;
            ff += f_m * f_m;
            FIRE_power += f_m * v_m;
            vv += v_m * v_m;
        }
    }
    // ================================================

    if (FIRE_power < 0.0) {
        count_cell_power++;
    }

    // ========== SERIAL MAX-FORCE SEARCH (small loop) ==========
    realforce = 0.0;
    for (auto vertex : vertices_) {
        if (vertex->type_ != 4) {
            continue;
        }
        double fm2 = 0.0;
        for (int m = 0; m < 3; m++) {
            double fm = vertex->volumeForce_[m] + vertex->interfaceForce_[m] + vertex->linkForce_[m];
            realforce += fm * fm;
            fm2 += fm * fm;
        }
        CellMaxForce_ = max(CellMaxForce_, fm2);
        if (fm2 == CellMaxForce_) {
            MaxVertex = vertex;
        }
    }
    // ==========================================================

    return 0;
}

int     Run::record(){
    stringstream filename;
    filename << "000000record"<<interface_->s0_<<".txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if(dumpflag8){out<< "countshear "<<"Cellff "<<"Fiberff "<<"time "<< "link_average_length " << "link_ff"<<endl;  dumpflag8=false;}
    out <<  left<<setw(12)<< count_shear ;
    out<< "  "<<setw(12) << sqrt( cell_force_min/3/innerSize );
    out<< "  "<<setw(12) << sqrt( fiber_force_min/3/nodes_.size() );
    out<< "  "<<setw(12) << simulation_time_ ;
    out<<"   "<<setw(12) << link_length ;
    out<< "  "<<setw(12) << link_ff <<endl;
    out.close();

    return 0;
}

int     Run::initializeLinks() {
    links_.clear();
    for(auto cell : cells_){
        cell->link_=false;
    }
    for(auto polygon : polygons_){
        polygon->link_=false;
    }
    boundaryPolygons_.clear();
    for (auto polygon : polygons_) {
        if (polygon->type_ == 2) {
            boundaryPolygons_.push_back(polygon);
        }
    }
    std::vector<Node *> boundaryNodes_;
    std::vector<Node *> tmpNodes_;
    for (auto node : nodes_) {
        if (node->link_) {
            boundaryNodes_.push_back(node);
        }
    }
    // if (boundaryNodes_.size() < fiberLink_->N_) {
    //     fiberLink_->N_ = boundaryNodes_.size();
    // }
    std::default_random_engine generator(std::random_device{}());
    std::shuffle(boundaryNodes_.begin(), boundaryNodes_.end(), generator);
    // set pairs of polygon and node
    int countNode = 0;
    std::map<pair<Node*,Polygon*>,double> linkMap_;
    for (auto node : boundaryNodes_) {
        double minDist = 2;
        // if (node->alreadylinked_){
        //     continue;
        // }
        Polygon * pairPolygon = NULL;
        for (auto polygon : boundaryPolygons_) {
            if (polygon->link_) {
                continue;
            }
            if (!polygon->checkShape()) {
                continue;
            }
            bool skipFlag = false;
            for (auto cell : polygon->cells_) {
                if (cell->type_ > 0 && cell->link_) {
                    skipFlag = true;
                    break;
                }
            }
            if (skipFlag) {
                continue;
            }
            polygon->updateCenter();
            polygon->updateArea();
            if (polygon->area_ < fiberLink_->minArea_) {
                continue;
            }
            double dx[3];
            dx[0] = node->position_[0] - polygon->center_[0];
            dx[1] = node->position_[1] - polygon->center_[1];
            dx[2] = node->position_[2] - polygon->center_[2];
        //    box_->resetDistance(dx);
            double dist = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
            if (dist > 3.) {
                continue;
            }
            if (dist < minDist) {
                minDist = dist;
                pairPolygon = polygon;
            }
        }
        linkMap_[make_pair(node,pairPolygon)]=minDist;
    }
    // sort the linkMap by second's value
    // std::sort(linkMap_.begin(), linkMap_.end(), [](const pair<Node*,Polygon*> &a, const pair<Node*,Polygon*> &b) {
    //     return a.second < b.second;
    // });
    std::vector<std::pair<std::pair<Node*, Polygon*>, double>> vec(linkMap_.begin(), linkMap_.end());
    sort(vec.begin(), vec.end(), [](const std::pair<std::pair<Node*, Polygon*>, double> &a, const std::pair<std::pair<Node*, Polygon*>, double> &b) {
        return a.second < b.second;
    });
    for (auto link : vec) {
        Node * node = link.first.first;
        Polygon * pairPolygon = link.first.second;
        if (pairPolygon != NULL) {
            if (node->alreadylinked_){
                continue;
            }
            if (pairPolygon->link_) {
                continue;
            }
            bool skipFlag = false;
            for (auto cell : pairPolygon->cells_) {
                if (cell->type_ > 0 && cell->link_) {
                    skipFlag = true;
                    break;
                }
            }
            if (skipFlag) {
                continue;
            }
            Link * link = new Link(this, pairPolygon, node);
            link->l0_ = linkMap_[make_pair(node,pairPolygon)];
            links_.push_back(link);
            node->alreadylinked_=true;
            pairPolygon->link_ = true;
            for (auto cell : pairPolygon->cells_) {
                if (cell->type_ > 0) {
                    cell->link_ = true;
                }
            }
            countNode++;
            // printf("link number: %d\n", countNode);
            if(links_.size() >= fiberLink_->N_) {
                break;
            }
        }
    }

    printf("initialize links: %ld\n", links_.size());
    fiberLink_->updateForces();
    doc();
    printf("linkff: %f\n", link_ff);
//    int count = 0;
//    for (auto link : links_) {
//        cout << count << " " << link->polygon_->id_ << " " << link->node_->id_ << endl;
//        count++;
//    }
    return 0;
}

int     Run::updateVerticesPosition() {
    double cR = sqrt(2.0*mu_*kB_*temperature_*dt_);
    for (long int i = 0; i < vertices_.size(); i++) {
        for (int m = 0; m < 3; m++) {
            vertices_[i]->position_[m] = vertices_[i]->position_[m] + vertices_[i]->velocity_[m] * dt_ ;
        }
        box_->resetPosition(vertices_[i]->position_);
    }

    return 0;
}

int     Run::updatePolygonVertices() {
    // update vertices in polygon
    for (long int i = 0; i < polygons_.size(); i++) {
        polygons_[i]->updateVertices();
    }

    return 0;
}

int     Run::updateCellVertices() {
    // update vertices in cell
    updatePolygonVertices();
    for (auto cell : cells_) {
        cell->vertices_.clear();
        for (auto polygon : cell->polygons_) {
            for (auto vertex : polygon->vertices_) {
                if (std::find(cell->vertices_.begin(), cell->vertices_.end(), vertex) == cell->vertices_.end()) {
                    // new vertex to be added
                    cell->vertices_.push_back(vertex);
                }
            }
        }
    }
    return 0;
}

int     Run::updateVerticesVelocity() {
    for (auto vertex : vertices_) {
        for (int m = 0; m < 3; m++) {
            vertex->velocity_[m] = mu_ * (vertex->volumeForce_[m] + vertex->interfaceForce_[m]+vertex->linkForce_[m]+ vertex->contactForce_[m]);
        }
    }
    // remove drift velocity
    double averageVelocity[3] = {0., 0., 0.};
    // for (auto vertex : vertices_) {
    //     for (int m = 0; m < 3; m++) {
    //         averageVelocity[m] = averageVelocity[m] + vertex->velocity_[m];
    //     }
    // }
    // for (int m = 0; m < 3; m++) {
    //     averageVelocity[m] = averageVelocity[m] / vertices_.size();
    // }
    for (auto vertex : vertices_) {
        for (int m = 0; m < 3; m++) {
            vertex->velocity_[m] = vertex->velocity_[m] - averageVelocity[m];
        }
    }

    return 0;
}

int     Run::FIREupdateVerticesPosition(double Cell_dt, int iter) {
    
    // double averageVelocity[3] = {0., 0., 0.};
    // for (auto vertex : vertices_) {
    //     for (int m = 0; m < 3; m++) {
    //         averageVelocity[m] = averageVelocity[m] + vertex->velocity_[m];
    //     }
    // }
    // for (int m = 0; m < 3; m++) {
    //     averageVelocity[m] = averageVelocity[m] / vertices_.size();
    // }
    // for (auto vertex : vertices_) {
    //     for (int m = 0; m < 3; m++) {
    //         vertex->velocity_[m] = vertex->velocity_[m] - averageVelocity[m];
    //     }
    // }    
    #pragma omp parallel for
    for (size_t i = 0; i < vertices_.size(); i++){
        for (int m = 0; m < 3; m++) {
            vertices_[i]->position_[m] += vertices_[i]->velocity_[m]*Cell_dt;
        }
        box_->resetPosition(vertices_[i]->position_);
    }
    
    return 0;
}

int     Run::moveCell(){
    double masspoint[3]={0.0,0.0,0.0};
    for(auto vertex:vertices_){
        for (int m = 0; m < 3; m++) {
            masspoint[m]+=vertex->position_[m];
        }
    }
    for(int m=0;m<3;m++){
        masspoint[m]=masspoint[m]/vertices_.size();
    }
    for(auto vertex:vertices_){
        for (int m = 0; m < 3; m++) {
            vertex->position_[m]-=masspoint[m];
        }
    }
    return 0;
}

int     Run::FIREupdateVerticesVelocity(double Cell_dt) {
    #pragma omp parallel for
    for (size_t i = 0; i < vertices_.size(); i++) {
        for (int m = 0; m < 3; m++) {
            vertices_[i]->velocity_[m] += Cell_dt 
                *mass* (vertices_[i]->volumeForce_[m] 
                + vertices_[i]->interfaceForce_[m]+vertices_[i]->linkForce_[m]+vertices_[i]->contactForce_[m] 
                );
        }
    }
    double averageVelocity[3] = {0., 0., 0.};
    // for (auto vertex : vertices_) {
    //     for (int m = 0; m < 3; m++) {
    //         averageVelocity[m] = averageVelocity[m] + vertex->velocity_[m];
    //     }
    // }
    // for (int m = 0; m < 3; m++) {
    //     averageVelocity[m] = averageVelocity[m] / vertices_.size();
    // }
    #pragma omp parallel for
    for (size_t i = 0; i < vertices_.size(); i++) {
        for (int m = 0; m < 3; m++) {
            vertices_[i]->velocity_[m] = vertices_[i]->velocity_[m] - averageVelocity[m];
        }
    }    

    return 0;
}

void    Run::shearing(int halfwidth){
    double shearrate=0.005;
     for (auto node : nodes_) {
         if (node->fixed_ == true) {   
            {
             if(node->position_[2]>0){
                 node->position_[1]=node->position_[1]+shearrate*halfwidth;
                 box_->resetPosition2(node->position_);           
             }
             if(node->position_[2]<0){
                 node->position_[1]=node->position_[1]-shearrate*halfwidth;
                 box_->resetPosition2(node->position_);         
             }                         
         } 
      }         
     }  
 }    

void    Run::setFixedNodes(int halfwidth){
    int count=0;
    for (auto node : nodes_) {
        if (node->position_[2] == -halfwidth || node->position_[2] == halfwidth) {
            node->fixed_ = true;
            count++;
        }
    }
    std::cout<< "fixed nodes: "<<count<<endl;
}   

int     Run::FIREupdateNodesVelocity(double FIRE_dt) {
    #pragma omp parallel for
    for (size_t i = 0; i < nodes_.size(); i++) {
        if (nodes_[i]->fixed_ == true) {
            continue;
        } 
        for (int m = 0; m < 3; m++) {
            nodes_[i]->velocity_[m] += FIRE_dt 
                * (nodes_[i]->stretchForce_[m] 
                + nodes_[i]->bendForce_[m] 
                + nodes_[i]->linkForce_[m]);
        }
    }
    return 0;
}

int     Run::updateEdgeCells() {
    for (auto edge : edges_) {
        edge->cells_.clear();
    }
    for (auto cell : cells_) {
        for (auto polygon : cell->polygons_) {
            for (auto edge : polygon->edges_) {
                if (std::find(edge->cells_.begin(), edge->cells_.end(), cell) == edge->cells_.end()) {
                    // new cell to be added
                    edge->cells_.push_back(cell);
                }
            }
        }
    }

    return 0;
}

int     Run::updateEdgePolygon() {
    bool skipFlag = false;
    for (auto polygon : polygons_){
        polygon->edges_.clear();
        for (auto vertex : polygon->vertices_){
            for (auto edge : vertex->edges_){
                skipFlag = false;
                for (auto vertex2 : edge->vertices_){
                    if (std::find(polygon->vertices_.begin(), polygon->vertices_.end(), vertex2) == polygon->vertices_.end()) {
                        skipFlag = true;
                        break;
                    }                 
                }
                if(!skipFlag){
                    if (std::find(polygon->edges_.begin(), polygon->edges_.end(), edge) == polygon->edges_.end()) {
                        // new edge to be added
                        polygon->edges_.push_back(edge);
                    }
                }
            }
        }
    }

    return 0;
}

int     Run::updateEmptyCells() {
    for (auto polygon : polygons_) {
        polygon->type_ = 0;
    }
    for (auto vertex : vertices_) {
        vertex->type_ = 0;
    }
    for (auto edge : edges_) {
        edge->type_ = 0;
    }
    for (auto cell : cells_) {
        if (cell->type_ > 0 ) {
            for (auto polygon : cell->polygons_) {
                polygon->type_ = 1;
            }
        }
    }
    for (auto polygon : polygons_) {
        if (polygon->type_ == 1) {
            if (polygon->cells_[0]->type_ == 0 || polygon->cells_[1]->type_ == 0) {
                polygon->type_ = 2;
            }
//            if (polygon->cells_[0]->type_ < 0 || polygon->cells_[1]->type_ < 0) {
//                polygon->type_ = 2;
//            }
        }
       
        if (polygon->cells_.size()==1){
            polygon->boundary_=true;
        }
        
    }

    for (auto edge : edges_) {
        int n = 0;
        for (auto cell : edge->cells_) {
            if (cell->type_ > 0) {
                n++;
            }
        }
        edge->type_ = n;
    }
    for (auto vertex : vertices_) {
        int n = 0;
        for (auto cell : vertex->cells_) {
            if (cell->type_ > 0) {
                n++;
            }
        }
        vertex->type_ = n;
    }

    // check isolated cell
    for (auto cell : cells_) {
        if (cell->type_ > 0 ) {
            bool isolated = true;
            for (auto polygon : cell->polygons_) {
                if (polygon->type_ != 2) {
                    isolated = false;
                    break;
                }
            }
            if (isolated) {
                cell->type_ = 0;
                for (auto polygon : cell->polygons_) {
                    polygon->type_ = 0;
                    for (auto edge: polygon->edges_) {
                        edge->type_ = 0;
                        for (auto vertex : edge->vertices_) {
                            vertex->type_ = 0;
                        }
                    }
                }
            }
        }
    }

    return 0;
}

int     Run::FIREupdateNodesPosition(double FIRE_dt) {
    #pragma omp parallel for
    for (size_t i = 0; i < nodes_.size(); i++) {
        if (nodes_[i]->fixed_ == true) {
            continue;
        } 
        for (int m = 0; m < 3; m++) {
            nodes_[i]->position_[m] = nodes_[i]->position_[m] + nodes_[i]->velocity_[m] * FIRE_dt;
        }
        box_->resetPosition2(nodes_[i]->position_);
    }
    return 0;
}

int     Run::FIREupdateVerticesPosition2(double Cell_dt, int iter){ 
    for(auto vertex:vertices_){
        if (vertex->type_!=4){
            for (int m = 0; m < 3; m++) {
                vertex->position_[m]+=vertex->velocity_[m]*Cell_dt;
            }            
        }
        else{
            for (int m = 0; m < 3; m++) {
                vertex->position_[m]+=vertex->velocity_[m]*dt_;
            }
        }


    }
    
    return 0;    
}

int     Run::FIREupdateVerticesVelocity2(double Cell_dt) {
    for (auto vertex : vertices_) {
        if (vertex->type_==4){
            for (int m = 0; m < 3; m++) {
                vertex->velocity_[m] += Cell_dt 
                    *mass* (vertex->volumeForce_[m] 
                    + vertex->interfaceForce_[m]+vertex->linkForce_[m] 
                    );
            } 
        }
        else{
            for (int m = 0; m < 3; m++) {
                vertex->velocity_[m] += dt_ 
                    *mass* (vertex->volumeForce_[m] 
                    + vertex->interfaceForce_[m]+vertex->linkForce_[m] 
                    );
            }            
        }

    }
    double averageVelocity[3] = {0., 0., 0.};
    for (auto vertex : vertices_) {
        for (int m = 0; m < 3; m++) {
            averageVelocity[m] = averageVelocity[m] + vertex->velocity_[m];
        }
    }
    for (int m = 0; m < 3; m++) {
        averageVelocity[m] = averageVelocity[m] / vertices_.size();
    }
    for (auto vertex : vertices_) {
        for (int m = 0; m < 3; m++) {
            vertex->velocity_[m] = vertex->velocity_[m] - averageVelocity[m];
        }
    }    

    return 0;
}

int     Run::updateVertexEdges() {
    for (long int i = 0; i < vertices_.size(); i++) {
        vertices_[i]->edges_.clear();
    }
    for (long int i = 0; i < edges_.size(); i++) {
        edges_[i]->vertices_[0]->edges_.push_back(edges_[i]);
        edges_[i]->vertices_[1]->edges_.push_back(edges_[i]);
    }

    return 0;
}

int     Run::updateVertexCells() {
    for (auto vertex : vertices_) {
        vertex->cells_.clear();
    }
    for (auto cell : cells_) {
        for (auto polygon : cell->polygons_) {
            for (auto edge : polygon->edges_) {
                for (auto vertex : edge->vertices_) {
                    if (std::find(vertex->cells_.begin(), vertex->cells_.end(), cell) == vertex->cells_.end()) {
                        // new cell to be added
                        vertex->cells_.push_back(cell);
                    }
                }
            }
        }
    }

//    for (long int i = 0; i < vertices_.size(); i++) {
//        printf("%d\n", vertices_[i]->cells_.size());
//    }

    return 0;
}

int     Run::updatePolygonCells() {
    for (long int i = 0; i < polygons_.size(); i++) {
        polygons_[i]->cells_.clear();
    }
    for (long int i = 0; i < cells_.size(); i++) {
        for (int j = 0; j < cells_[i]->polygons_.size(); j++) {
            cells_[i]->polygons_[j]->cells_.push_back(cells_[i]);
        }
    }

    return 0;
}

int     Run::updateCellShapeIndex() {
    for (auto cell : cells_) {
        double area = 0.;
        for (auto polygon : cell->polygons_) {
            area += polygon->area_;
        }
        cell->shapeIndex_ = area * pow(cell->volume_, (-1.0)*2.0/3.0);
    }

    return 0;
}

int     Run::updateNodesPosition() {
    for (auto node : nodes_) {
        if (node->fixed_ == true) {
            continue;
        }
        for (int m = 0; m < 3; m++) {
            node->position_[m] = node->position_[m] + node->velocity_[m] * dt_;
        }
        box_->resetPosition2(node->position_);
    }

    return 0;
}

int     Run::updateNodesVelocity() {
    for (auto node : nodes_) {
        if (node->fixed_ == true) {
            continue;
        }
        for (int m = 0; m < 3; m++) {
            node->velocity_[m] = mu_ * (node->stretchForce_[m] + node->bendForce_[m]+node->linkForce_[m]);
        }
    }

    return 0;
}

int     Run::updateGeoinfo() {
    // update edge midpoint and length
    #pragma omp parallel for
    for (long int i = 0; i < (long int)edges_.size(); i++) {
        edges_[i]->update();
    }
    // update polygon center position
    #pragma omp parallel for
    for (long int i = 0; i < (long int)polygons_.size(); i++) {
        polygons_[i]->updateCenter();
    }

    return 0;
}

int     Run::deleteVertex(Vertex * vertex) {
    auto it = find(vertices_.begin(), vertices_.end(), vertex);
    if (it != vertices_.end()) {
//        int index = it - vertices_.begin();
        vertices_.erase(it);
    } else {
        printf("vertex %ld not found in vertices_\n", vertex->id_);
        exit(1);
    }
    delete vertex;

    return 0;
}

int     Run::deleteEdge(Edge * edge) {
    auto it = find(edges_.begin(), edges_.end(), edge);
    if (it != edges_.end()) {
        edges_[it-edges_.begin()]->markToDelete_ = true;
//        edges_.erase(it);
    } else {
        printf("edge %ld not found in edges_\n", edge->id_);
        exit(1);
    }
//    delete edge;

    return 0;
}

int     Run::deletePolygon(Polygon * polygon) {
    auto it = find(polygons_.begin(), polygons_.end(), polygon);
    if (it != polygons_.end()) {
//        int index = it - vertices_.begin();
        polygons_.erase(it);
    } else {
        printf("polygon %ld not found in polygons_\n", polygon->id_);
        exit(1);
    }
    delete polygon;

    return 0;
}

Edge *  Run::addEdge(Vertex * v0, Vertex * v1) {
    Edge * edge = new Edge(this, count_edges_);
    count_edges_ += 1;
    edges_.push_back(edge);
    if (v0->id_ < v1->id_) {
        edge->vertices_.push_back(v0);
        edge->vertices_.push_back(v1);
    } else {
        edge->vertices_.push_back(v1);
        edge->vertices_.push_back(v0);
    }
    edge->update();
    edge->candidate_ = false;

    return edge;
}

int     Run::dumpmaxvertex(){
    stringstream filename;
    filename << setw(7) << setfill('0') << (long int) (floor(simulation_time_ + 0.01 * dt_)) << ".MAXVertices.vtk";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    std::vector<Vertex*> tempover;
    tempover.push_back(MaxVertex);
    out << "# vtk DataFile Version 2.0" << endl;
    out << "polydata" << endl;
    out << "ASCII" << endl;
    out << "DATASET POLYDATA" << endl;
    out << "POINTS " << vertices_.size() << " double" << endl;
    for (long int i = 0; i < vertices_.size(); i++) {

            // reset vertex id for dumping polygons
            vertices_[i]->dumpID_ = i;
            out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
            out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
            out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
            out << endl;
        
    }
    out << endl;

    out << "VERTICES " << tempover.size() << " " << 2*tempover.size()<< endl;
    for (long int i = 0; i < tempover.size(); i++) {
        out << left << setw(6) << 1;
        out << " " << left << setw(6) << tempover[i]->dumpID_;
        out << endl;        
    }
    out << "CELL_DATA " << tempover.size() << endl;
    out << "SCALARS vertice int" << endl;
    out << "LOOKUP_TABLE default" << endl;
    for (long int i = 0; i < tempover.size(); i++) {
        out << left << setw(6) << 1 << endl;
    }
    out << endl;
    out.close();

    return 0;
}

int     Run::dumpconfigurationVtkShear(){
 //////////////////////////////////////////////////////////////////////////////////////
    stringstream filename;
    filename << setw(7) << setfill('0') << (long int) (floor(count_shear)) << ".sample-shear.vtk";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "# vtk DataFile Version 2.0" << endl;
    out << "polydata" << endl;
    out << "ASCII" << endl;
    out << "DATASET POLYDATA" << endl;
    out << "POINTS " << vertices_.size() << " double" << endl;
    for (long int i = 0; i < vertices_.size(); i++) {
        // reset vertex id for dumping polygons
        vertices_[i]->dumpID_ = i;
        out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
        out << endl;
    }
    out << endl;

//    long int Nedges = 0;
//    for (long int i = 0; i < run->edges_.size(); i++) {
//        if (!run->edges_[i]->crossBoundary()) {
//            Nedges++;
//        }
//    }
//    out << "LINES " << Nedges << " " << 3*Nedges << endl;
//    for (long int i = 0; i < run->edges_.size(); i++) {
//        if (!run->edges_[i]->crossBoundary()) {
//            out << left << setw(6) << 2;
//            for (int j = 0; j < run->edges_[i]->vertices_.size(); j++) {
//                out << " " << left << setw(6) << run->edges_[i]->vertices_[j]->id_;
//            }
//            out << endl;
//        }
//    }
//    out << endl;

    updatePolygonVertices();
    long int Npolygons = 0;
    long int NpolygonVertices = 0;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (!polygons_[i]->crossBoundary() && polygons_[i]->type_ >0) {
            Npolygons++;
            NpolygonVertices += polygons_[i]->vertices_.size();
        }
    }
    out << "POLYGONS " << Npolygons << " " << Npolygons + NpolygonVertices << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (!polygons_[i]->crossBoundary() && polygons_[i]->type_ >0) {
            out << left << setw(6) << polygons_[i]->vertices_.size();
            for (int j = 0; j < polygons_[i]->vertices_.size(); j++) {
                out << " " << left << setw(6) << polygons_[i]->vertices_[j]->dumpID_;
            }
            out << endl;
        }
    }
    out << endl;
    out << "CELL_DATA " << Npolygons << endl;
    out << "SCALARS type int 1" << endl;
    out << "LOOKUP_TABLE default" << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            out << left << setw(6) << polygons_[i]->type_ << endl;
        }
    }
    out << endl;
//    updatePolygonVolumeRatio();
//    out << "CELL_DATA " << Npolygons << endl;
//    out << "SCALARS volumeRatio double 1" << endl;
//    out << "LOOKUP_TABLE default" << endl;
//    for (long int i = 0; i < polygons_.size(); i++) {
//        if (!polygons_[i]->crossBoundary()) {
//            out << left << setw(6) << polygons_[i]->dumpVolumeRatio_ << endl;
//        }
//    }
//    out << endl;

    out.close();

    stringstream ECMfilename;
    ECMfilename << setw(7) << setfill('0') << (long int)(floor(count_shear)) << ".ECM-shear.vtk";
    ofstream ECMout(ECMfilename.str().c_str());
    if (!ECMout.is_open()) {
        cout << "Error opening output file " << ECMfilename.str().c_str() << endl;
        exit(1);
    }
    ECMout << "# vtk DataFile Version 2.0" << endl;
    ECMout << "polydata" << endl;
    ECMout << "ASCII" << endl;
    ECMout << "DATASET POLYDATA" << endl;
    ECMout << "POINTS " << nodes_.size() << " double" << endl;
    for (long int i = 0; i < nodes_.size(); i++) {
        // reset vertex id for dumping polygons
        nodes_[i]->dumpID_ = i;
        ECMout << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[0];
        ECMout << " " << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[1];
        ECMout << " " << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[2];
        ECMout << endl;
    }
    ECMout << endl;

    long int Nfibers = 0;
    for (auto fiber : fibers_) {
        for (int i = 0; i < fiber->nodes_.size() - 1; i++) {
            Node * ni = fiber->nodes_[i];
            Node * nj = fiber->nodes_[i + 1];
            if (!box_->crossBoundary(ni->position_, nj->position_)) {
                Nfibers++;
            }
        }
    }
    ECMout << "LINES " << Nfibers << " " << 3*Nfibers << endl;
    for (auto fiber : fibers_) {
        for (int i = 0; i < fiber->nodes_.size() - 1; i++) {
            Node * ni = fiber->nodes_[i];
            Node * nj = fiber->nodes_[i + 1];
            if (!box_->crossBoundary(ni->position_, nj->position_)) {
                ECMout << left << setw(6) << 2;
                ECMout << " " << left << setw(6) << ni->dumpID_;
                ECMout << " " << left << setw(6) << nj->dumpID_;
                ECMout << endl;
            }
        }
    }
    ECMout << endl;

    ECMout << "CELL_DATA " << Nfibers << endl;
    ECMout << "SCALARS fiber double" << endl;
    ECMout << "LOOKUP_TABLE default" << endl;
    for (auto fiber : fibers_) {
        for (int i = 0; i < fiber->nodes_.size() - 1; i++) {
            Node * ni = fiber->nodes_[i];
            Node * nj = fiber->nodes_[i + 1];
            if (!box_->crossBoundary(ni->position_, nj->position_)) {
                double lt = 0.;
                for (int m = 0; m < 3; m++) {
                    lt = lt+pow ((ni->position_[m]-nj->position_[m]), 2.0) ;
                }
                lt = fiberElasticity_->ks_*(sqrt(lt) - fiberElasticity_->l0_);
                ECMout << left << setw(6) << lt << endl;
            }
        }
    }

    ECMout << endl;

    ECMout.close();
    //////////////////////////////////////////////////////////////////////////////////////
    stringstream Linkfilename;
    Linkfilename << setw(7) << setfill('0') << (long int)(floor(count_shear)) << ".link-shear.vtk";
    ofstream Linkout(Linkfilename.str().c_str());
    if (!Linkout.is_open()) {
        cout << "Error opening output file " << Linkfilename.str().c_str() << endl;
        exit(1);
    }
    Linkout << "# vtk DataFile Version 2.0" << endl;
    Linkout << "polydata" << endl;
    Linkout << "ASCII" << endl;
    Linkout << "DATASET POLYDATA" << endl;
    Linkout << "POINTS " << links_.size()*2 << " double" << endl;
    for (long int i = 0; i < links_.size(); i++) {
        Link * link = links_[i];
        // reset vertex id for dumping polygons
        Linkout << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[0];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[1];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[2];
        Linkout << endl;
        Linkout << right << setw(12) << scientific << setprecision(5) << link->node_->position_[0];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->node_->position_[1];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->node_->position_[2];
        Linkout << endl;
    }
    Linkout << endl;

    Linkout << "LINES " << links_.size() << " " << 3*links_.size() << endl;
    for (long int i = 0; i < links_.size(); i++) {
        Link * link = links_[i];
        Linkout << left << setw(6) << 2;
        Linkout << " " << left << setw(6) << 2*i;
        Linkout << " " << left << setw(6) << 2*i + 1;
        Linkout << endl;
    }
    Linkout << endl;

    Linkout.close();

    return 0;    
}

int     Run::dumpLinkedPolygons(){
    stringstream filename;
    filename << setw(7) << setfill('0') << (long int)(floor(simulation_time_)) << ".linkedpolygons.vtk";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "# vtk DataFile Version 2.0" << endl;
    out << "polydata" << endl;
    out << "ASCII" << endl;
    out << "DATASET POLYDATA" << endl;
    out << "POINTS " << vertices_.size() << " double" << endl;
    for (long int i = 0; i < vertices_.size(); i++) {
        // reset vertex id for dumping polygons
        vertices_[i]->dumpID_ = i;
        out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
        out << endl;
    }
    out << endl;

    long int Npolygons = 0;
    long int NpolygonVertices = 0;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (!polygons_[i]->crossBoundary() && polygons_[i]->link_ == true) {
            Npolygons++;
            NpolygonVertices += polygons_[i]->vertices_.size();
        }
    }
    out << "POLYGONS " << Npolygons << " " << Npolygons + NpolygonVertices << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (!polygons_[i]->crossBoundary() && polygons_[i]->link_ == true) {
            out << left << setw(6) << polygons_[i]->vertices_.size();
            for (int j = 0; j < polygons_[i]->vertices_.size(); j++) {
                out << " " << left << setw(6) << polygons_[i]->vertices_[j]->dumpID_;
            }
            out << endl;
        }
    }
    out << endl;
    out.close();
    
    return 0;
}

int     Run::dumpConfigurationVtk() {
    //////////////////////////////////////////////////////////////////////////////////////
    updatePolygonVertices();
    //////////////////////////////////////////////////////////////////////////////////////
    stringstream filename;
    filename << setw(7) << setfill('0') << (long int)(floor(simulation_time_+0.01*dt_)) << ".sample.vtk";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "# vtk DataFile Version 2.0" << endl;
    out << "polydata" << endl;
    out << "ASCII" << endl;
    out << "DATASET POLYDATA" << endl;
    out << "POINTS " << vertices_.size() << " double" << endl;
    for (long int i = 0; i < vertices_.size(); i++) {
        // reset vertex id for dumping polygons
        vertices_[i]->dumpID_ = i;
        out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
        out << endl;
    }
    out << endl;

//    long int Nedges = 0;
//    for (long int i = 0; i < run->edges_.size(); i++) {
//        if (!run->edges_[i]->crossBoundary()) {
//            Nedges++;
//        }
//    }
//    out << "LINES " << Nedges << " " << 3*Nedges << endl;
//    for (long int i = 0; i < run->edges_.size(); i++) {
//        if (!run->edges_[i]->crossBoundary()) {
//            out << left << setw(6) << 2;
//            for (int j = 0; j < run->edges_[i]->vertices_.size(); j++) {
//                out << " " << left << setw(6) << run->edges_[i]->vertices_[j]->id_;
//            }
//            out << endl;
//        }
//    }
//    out << endl;

    updatePolygonVertices();
    long int Npolygons = 0;
    long int NpolygonVertices = 0;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            Npolygons++;
            NpolygonVertices += polygons_[i]->vertices_.size();
        }
    }
    out << "POLYGONS " << Npolygons << " " << Npolygons + NpolygonVertices << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            out << left << setw(6) << polygons_[i]->vertices_.size();
            for (int j = 0; j < polygons_[i]->vertices_.size(); j++) {
                out << " " << left << setw(6) << polygons_[i]->vertices_[j]->dumpID_;
            }
            out << endl;
        }
    }
    out << endl;

    out << "CELL_DATA " << Npolygons << endl;
    out << "SCALARS type int 1" << endl;
    out << "LOOKUP_TABLE default" << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            out << left << setw(6) << polygons_[i]->type_ << endl;
        }
    }
    out << endl;

    out.close();

    //////////////////////////////////////////////////////////////////////////////////////
    stringstream filename2;
    filename2 << setw(7) << setfill('0') << (long int)(floor(simulation_time_+0.01*dt_)) << ".extra.vtk";
    ofstream out2(filename2.str().c_str());
    if (!out2.is_open()) {
        cout << "Error opening output file " << filename2.str().c_str() << endl;
        exit(1);
    }
    out2 << "# vtk DataFile Version 2.0" << endl;
    out2 << "polydata" << endl;
    out2 << "ASCII" << endl;
    out2 << "DATASET POLYDATA" << endl;

    long int Nvertices = 0;
    for (auto vertex : vertices_) {
        if (vertex->type_ > 0) {
        // reset vertex id for dumping polygons
            vertex->dumpID_ = Nvertices;
            Nvertices++;
        }
    }
    out2 << "POINTS " << Nvertices << " double" << endl;
    for (auto vertex : vertices_) {
        if (vertex->type_ > 0) {
            out2 << right << setw(12) << scientific << setprecision(5) << vertex->position_[0];
            out2 << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[1];
            out2 << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[2];
            out2 << endl;
        }
    }
    out2 << endl;

    long int Nedges = 0;
    long int NedgeVertices = 0;
    for (auto edge : edges_) {
        if (edge->type_ >= 2 && !edge->crossBoundary()) {
            Nedges++;
            NedgeVertices += 2;
        }
    }
    out2 << "LINES " << Nedges << " " << Nedges + NedgeVertices << endl;
    for (auto edge : edges_) {
        if (edge->type_ >= 2 && !edge->crossBoundary()) {
            out2 << left << setw(6) << 2;
            out2 << " " << left << setw(6) << edge->vertices_[0]->dumpID_;
            out2 << " " << left << setw(6) << edge->vertices_[1]->dumpID_;
            out2 << endl;
        }
    }
    out2 << endl;

    out2 << "POINT_DATA " << Nvertices << endl;
    out2 << "SCALARS type int 1" << endl;
    out2 << "LOOKUP_TABLE default" << endl;
    for (auto vertex : vertices_) {
        if (vertex->type_ > 0) {
            out2 << left << setw(6) << vertex->type_ + 10 << endl;
        }
    }
    out2 << endl;

    out2.close();

    //////////////////////////////////////////////////////////////////////////////////////
    stringstream filename1;
    filename1 << setw(7) << setfill('0') << (long int)(floor(simulation_time_+0.01*dt_)) << ".empty.vtk";
    ofstream out1(filename1.str().c_str());
    if (!out1.is_open()) {
        cout << "Error opening output file " << filename1.str().c_str() << endl;
        exit(1);
    }
    out1 << "# vtk DataFile Version 2.0" << endl;
    out1 << "polydata" << endl;
    out1 << "ASCII" << endl;
    out1 << "DATASET POLYDATA" << endl;
    out1 << "POINTS " << vertices_.size() << " double" << endl;
    for (long int i = 0; i < vertices_.size(); i++) {
        // reset vertex id for dumping polygons
        vertices_[i]->dumpID_ = i;
        out1 << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
        out1 << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
        out1 << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
        out1 << endl;
    }
    out1 << endl;

    Npolygons = 0;
    NpolygonVertices = 0;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ != 1 && !polygons_[i]->crossBoundary()) {
            Npolygons++;
            NpolygonVertices += polygons_[i]->vertices_.size();
        }
    }
    out1 << "POLYGONS " << Npolygons << " " << Npolygons + NpolygonVertices << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ != 1 && !polygons_[i]->crossBoundary()) {
            out1 << left << setw(6) << polygons_[i]->vertices_.size();
            for (int j = 0; j < polygons_[i]->vertices_.size(); j++) {
                out1 << " " << left << setw(6) << polygons_[i]->vertices_[j]->dumpID_;
            }
            out1 << endl;
        }
    }
    out1 << endl;

    out1 << "CELL_DATA " << Npolygons << endl;
    out1 << "SCALARS type int 1" << endl;
    out1 << "LOOKUP_TABLE default" << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ != 1 && !polygons_[i]->crossBoundary()) {
            out1 << left << setw(6) << polygons_[i]->type_ << endl;
        }
    }
    out1 << endl;

    out1.close();


    stringstream ECMfilename;
    ECMfilename << setw(7) << setfill('0') << (long int)(floor(simulation_time_+0.01*dt_)) << ".ECM.vtk";
    ofstream ECMout(ECMfilename.str().c_str());
    if (!ECMout.is_open()) {
        cout << "Error opening output file " << ECMfilename.str().c_str() << endl;
        exit(1);
    }
    ECMout << "# vtk DataFile Version 2.0" << endl;
    ECMout << "polydata" << endl;
    ECMout << "ASCII" << endl;
    ECMout << "DATASET POLYDATA" << endl;
    ECMout << "POINTS " << nodes_.size() << " double" << endl;
    for (long int i = 0; i < nodes_.size(); i++) {
        // reset vertex id for dumping polygons
        nodes_[i]->dumpID_ = i;
        ECMout << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[0];
        ECMout << " " << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[1];
        ECMout << " " << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[2];
        ECMout << endl;
    }
    ECMout << endl;

    long int Nfibers = 0;
    for (auto fiber : fibers_) {
        for (int i = 0; i < fiber->nodes_.size() - 1; i++) {
            Node * ni = fiber->nodes_[i];
            Node * nj = fiber->nodes_[i + 1];
            if (!box_->crossBoundary(ni->position_, nj->position_)) {
                Nfibers++;
            }
        }
    }
    ECMout << "LINES " << Nfibers << " " << 3*Nfibers << endl;
    for (auto fiber : fibers_) {
        for (int i = 0; i < fiber->nodes_.size() - 1; i++) {
            Node * ni = fiber->nodes_[i];
            Node * nj = fiber->nodes_[i + 1];
            if (!box_->crossBoundary(ni->position_, nj->position_)) {
                ECMout << left << setw(6) << 2;
                ECMout << " " << left << setw(6) << ni->dumpID_;
                ECMout << " " << left << setw(6) << nj->dumpID_;
                ECMout << endl;
            }
        }
    }
    ECMout << endl;

    ECMout << "CELL_DATA " << Nfibers << endl;
    ECMout << "SCALARS fiber double" << endl;
    ECMout << "LOOKUP_TABLE default" << endl;
    for (auto fiber : fibers_) {
        for (int i = 0; i < fiber->nodes_.size() - 1; i++) {
            Node * ni = fiber->nodes_[i];
            Node * nj = fiber->nodes_[i + 1];
            if (!box_->crossBoundary(ni->position_, nj->position_)) {
                double lt = 0.;
                for (int m = 0; m < 3; m++) {
                    lt = lt+pow ((ni->position_[m]-nj->position_[m]), 2.0) ;
                }
                lt = fiberElasticity_->ks_*(sqrt(lt) - fiberElasticity_->l0_);
                ECMout << left << setw(6) << lt << endl;
            }
        }
    }

    ECMout << endl;

    ECMout.close();
    //////////////////////////////////////////////////////////////////////////////////////
    stringstream Linkfilename;
    Linkfilename << setw(7) << setfill('0') << (long int)(floor(simulation_time_+0.01*dt_)) << ".link.vtk";
    ofstream Linkout(Linkfilename.str().c_str());
    if (!Linkout.is_open()) {
        cout << "Error opening output file " << Linkfilename.str().c_str() << endl;
        exit(1);
    }
    Linkout << "# vtk DataFile Version 2.0" << endl;
    Linkout << "polydata" << endl;
    Linkout << "ASCII" << endl;
    Linkout << "DATASET POLYDATA" << endl;
    Linkout << "POINTS " << links_.size()*2 << " double" << endl;
    for (long int i = 0; i < links_.size(); i++) {
        Link * link = links_[i];
        // reset vertex id for dumping polygons
        Linkout << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[0];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[1];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[2];
        Linkout << endl;
        Linkout << right << setw(12) << scientific << setprecision(5) << link->node_->position_[0];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->node_->position_[1];
        Linkout << " " << right << setw(12) << scientific << setprecision(5) << link->node_->position_[2];
        Linkout << endl;
    }
    Linkout << endl;

    Linkout << "LINES " << links_.size() << " " << 3*links_.size() << endl;
    for (long int i = 0; i < links_.size(); i++) {
        Link * link = links_[i];
        Linkout << left << setw(6) << 2;
        Linkout << " " << left << setw(6) << 2*i;
        Linkout << " " << left << setw(6) << 2*i + 1;
        Linkout << endl;
    }
    Linkout << endl;

    Linkout.close();

    return 0;
}

int     Run::dumpCellCenter() {
    updateCellVertices();
    stringstream filename;
    filename << "cellCenter.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "time ";
    out << left << setw(12) << simulation_time_;
    out << endl;

    for (auto cell : cells_) {
        double center[3] = {0., 0., 0.};
        double reference[3];
        for (int m = 0; m < 3; m++) {
            reference[m] = cell->vertices_[0]->position_[m];
        }
        for (auto vertex : cell->vertices_) {
            double dx[3];
            for (int m = 0; m < 3; m++) {
                dx[m] = (vertex->position_[m] - reference[m]);
            }
            box_->resetDistance(dx);
            for (int m = 0; m < 3; m++) {
                center[m] = center[m] + dx[m];
            }
        }
        for (int m = 0; m < 3; m++) {
            center[m] = center[m]/cell->vertices_.size() + reference[m];
        }
        box_->resetPosition(center);
        out << left << setw(6) << cell->id_;
        out << " " << right << setw(12) << scientific << setprecision(5) << center[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << center[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << center[2];
        out << endl;
    }
    out << endl;

    out.close();

    return 0;
}

int     Run::dumpCellShapeIndex() {
    updateCellShapeIndex();
    stringstream filename;
    filename << "cellShapeIndex.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "time ";
    out << left << setw(12) << simulation_time_;
    double averageShapeIndex = 0.;
    for (auto cell : cells_) {
        averageShapeIndex += cell->shapeIndex_;
    }
    averageShapeIndex /= cells_.size();
    out << " " << left << setw(12) << averageShapeIndex;
    out << endl;

    for (auto cell : cells_) {
        out << left << setw(6) << cell->id_;
        out << " " << cell->shapeIndex_;
        out << endl;
    }
    out << endl;

    out.close();

    return 0;
}

int     Run::dumpCellVolume() {
    stringstream filename;
    filename << "cellVolume.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "time ";
    out << left << setw(12) << simulation_time_;
    double totalVolume = 0.;
    for (auto cell : cells_) {
        totalVolume += cell->volume_;
    }
    out << " " << left << setw(12) << totalVolume;
    out << endl;

    for (auto cell : cells_) {
        out << left << setw(6) << cell->id_;
        out << " " << cell->volume_;
        out << endl;
    }
    out << endl;

    out.close();

    return 0;
}
int     Run::dumpForce(){
    stringstream filename;
    filename << "000001rmsForce"<<interface_->s0_<<".txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    if(dumpflag1){
        out << "time ";
        out<<"   "<<"CellForce";
        out<<"     "<<"FiberForce";
        out<<"     "<<"LinkForce";
        out<<"     "<<"Totalforce_";
        out<<endl;      
        dumpflag1=false;  
    }
    int sss=links_.size();
    if(links_.size()==0){sss=1;}
    out << left << setw(12) << simulation_time_;
    out<<" "<<left<<setw(12)<<sqrt((realforce)/3/innerSize);
    out<<" "<<left<<setw(12)<<sqrt((Fiber_ff)/3/nodes_.size());
    out<<" "<<left<<setw(12)<<sqrt((link_ff)/3/sss);
    out<<" "<<left<<setw(12)<<sqrt(1);
    out<<endl;
    out.close();
    
    return 0;
}
int     Run:: dumpCellEnergy(){
    stringstream filename;
    filename << "000001CellEnergy"<<interface_->s0_<<".txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
/*  out << "time ";
    out << left << setw(12) << simulation_time_;
    out << endl; */
    //title
    if (dumpflag2)
    {
     out<<left<<"Shear_Count";
     out<<" "<<right<< setw(6)<<"Interface";
     out<<" "<<right<< setw(6)<<"Volume";
     out<<" "<<right<< setw(6)<<"Energy";
     out<<endl;
    }
    

//
    out << left << setw(6) << count_shear;
    out<<" "<<right<< setw(6)<<volume_->energy_;
    out<<" "<<right<< setw(6)<<interface_->energy_;  
    out<<"   "<<right<< setw(6)<<volume_->energy_+interface_->energy_;      

    out << endl;
    out.close();
    dumpflag2=false;
    return 0;

}
int     Run::dumpTopo() {
    stringstream filename;
    filename << "topo.txt";
//    ofstream out(filename.str().c_str(), std::ios::binary | std::ios_base::app);
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "time ";
    out << left << setw(12) << simulation_time_;
    out << endl;

    out << "vertices ";
    out << left << setw(12) << vertices_.size();
    out << endl;
    for (auto vertex : vertices_) {
        out << left << setw(6) << vertex->id_;
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[2];
        out << endl;
    }

    out << "edges ";
    out << left << setw(12) << edges_.size();
    out << endl;
    for (auto edge : edges_) {
        out << left << setw(6) << edge->id_;
        for (auto vertex : edge->vertices_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << vertex->id_;
        }
        out << endl;
    }

    out << "polygons ";
    out << left << setw(12) << polygons_.size();
    out << endl;
    for (auto polygon : polygons_) {
        out << left << setw(6) << polygon->id_;
        for (auto edge : polygon->edges_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << edge->id_;
        }
        out << endl;
    }

    out << "cells ";
    out << left << setw(12) << cells_.size();
    out << endl;
    for (auto cell : cells_) {
        out << left << setw(6) << cell->id_;
        for (auto polygon : cell->polygons_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << polygon->id_;
        }
        out << endl;
    }

    out << endl;
    out.close();

    return 0;
}
int     Run::dumpLinksNumber(){
    stringstream filename;
    filename << "000001LinksNumber"<<interface_->s0_<<".txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    if(dumpflag10){
        out << "countshear ";
        out<<" "<<"LinksNumber";
        out<<endl;      
        dumpflag10=false;  
    }
    out << left << setw(12) << count_shear;
    out<<" "<<left<< setw(12)<<count_links_update;
    out<<endl;
    out.close();
    return 0;
}
int     Run::dumpReconnection() {
    stringstream filename;
    filename << "reconnections.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }

    out << verboseReconnection_.str();
    verboseReconnection_.str("");

    out.close();

    return 0;
}
int     Run::dumptopology(){
    stringstream filename;
    filename << "topology.topo";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }

    out <<"vertices "<< vertices_.size() <<endl;
    for (long int i = 0; i < vertices_.size(); i++) {
            vertices_[i]->dumpID_ = i;
            out << left  << vertices_[i]->id_;
            out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
            out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
            out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
            out << endl;
        
    }
    out <<"edges "<<edges_.size()<<endl;

    for(auto edge:edges_){
        out<<edge->id_;
        for(auto vertex:edge->vertices_){
            out<<" "<<vertex->id_;
        }
        out<<endl;
    }
    out<<"polygons "<<polygons_.size()<<endl;
    for(auto polygon:polygons_){
        out<<polygon->id_;
            for(auto edge:polygon->edges_){
                out<<" "<<edge->id_;
            }
        out<<endl;
    }
    out<<"cells "<<cells_.size()<<endl;
    for(auto cell:cells_){
        out<<cell->id_;
        for(auto polygon:cell->polygons_){
            out<<" "<<polygon->id_;
        }
        out<<endl;
    }
    out.close();

    return 0;
}
int     Run::dumpEdgeLength(){
    stringstream filename;
    filename << "00bondLength.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out <<"edges "<<"length "<<edges_.size()<<endl;
    for(auto edge:edges_){
        out<<edge->id_<<" "<<edge->length_<<endl;
    }
    out<<"number of cells"<<cells_.size()<<endl;
    out.close();


    return 0;
}
int     Run::dumpFiberEnergy(){
    stringstream filename;
    filename << "000001FiberEnergy"<<interface_->s0_<<".txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    if(dumpflag9){
        out << "countshear";
        // out<<" "<<"FiberEnergy";
        // out<<" "<<"FiberEnergyDensity";
        // out<<" "<<"FiberEnergyDensity";
        out<<" "<<"TotalEnergy";
        out<<endl;      
        dumpflag9=false;  
    }
    out << left << setw(12) << count_shear;

    out<<" "<<left<< setw(12)<<fiberElasticity_->stretchEnergy_ + fiberElasticity_->bendEnergy_;  
    out<<endl;
    out.close();
    
    return 0;
}
int    Run::dumpEnergy(){
    stringstream filename;
    filename << "000001Energy"<<interface_->s0_<<".txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    if(dumpflag12){
        out << "time ";
        out<<"     "<<"TotalEnergy";
        out<<endl;      
        dumpflag12=false;  
    }
    out << left << setw(12) << simulation_time_;
    out<<" "<<left<< setw(12)<< fiberElasticity_->stretchEnergy_ + fiberElasticity_->bendEnergy_;
    out<<endl;
    out.close();
    
    return 0;
}
void    Run::RecordPresentState(){
    stringstream filename;
    filename << "sample2.topo";
    ofstream out(filename.str().c_str());    
    out <<"vertices "<< vertices_.size() <<endl;
    for (long int i = 0; i < vertices_.size(); i++) {
            out << left  << vertices_[i]->id_;
            out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
            out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
            out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
            out << endl;
        
    }
    out <<"edges "<<edges_.size()<<endl;

    for(auto edge:edges_){
        out<<edge->id_;
        for(auto vertex:edge->vertices_){
            out<<" "<<vertex->id_;
        }
        out<<endl;
    }
    out<<"polygons "<<polygons_.size()<<endl;
    for(auto polygon:polygons_){
        out<<polygon->id_;
            for(auto edge:polygon->edges_){
                out<<" "<<edge->id_;
            }
        out<<endl;
    }
    out<<"cells "<<cells_.size()<<endl;
    for(auto cell:cells_){
        out<<cell->id_;
        for(auto polygon:cell->polygons_){
            out<<" "<<polygon->id_;
            out<<" "<<cell->type_;
        }
        out<<endl;
    }
    out.close();
    stringstream filename2;
    filename2 << "ECM2.topo";    
    ofstream out2(filename2.str().c_str());
    out2 <<"nodes "<< nodes_.size() <<endl;
    for (long int i = 0; i < nodes_.size(); i++) {
            out2 << left  << nodes_[i]->id_;
            out2<< right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[0];
            out2 << " " << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[1];
            out2 << " " << right << setw(12) << scientific << setprecision(5) << nodes_[i]->position_[2];
            out2 <<" " <<right << setw(12) << scientific << setprecision(5) << nodes_[i]->link_;
            out2 << endl;      
    }
    out2 <<"fibers "<<fibers_.size()<<endl;
    for(auto fiber:fibers_){
        out2<<fiber->id_;
        for(auto node:fiber->nodes_){
            out2<<" "<<node->id_;
        }
        out2<<endl;
    }
    out2.close();
    stringstream filename3;
    filename3 << "link2.topo";    
    ofstream out3(filename3.str().c_str());
    out3 <<"nodes "<< links_.size() <<endl;
    for (long int i = 0; i < links_.size(); i++) {
        out3 << left  << links_[i]->node_->id_;
        out3 << right << setw(12) << links_[i]->polygon_->id_;
    }
    out3.close();
}
void    Run::RecordTeminal(){

    std::ofstream outFile("terminal_output.txt");
    if (!outFile.is_open()) {
        std::cerr << "Error opening output file" << std::endl;
    }
    
}

int     Run::dumpTopoShear(){
    stringstream filename;
    filename << "topoShear.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }

    out << "time ";
    out << left << setw(12) << count_shear;
    out << endl;

    out << "vertices ";
    out << left << setw(12) << vertices_.size();
    out << endl;


    for (auto vertex : vertices_) {
        out << left << setw(6) << vertex->id_;
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[2];
        out << endl;
    }

    out << "edges ";
    out << left << setw(12) << edges_.size();
    out << endl;
    for (auto edge : edges_) {
        out << left << setw(6) << edge->id_;
        for (auto vertex : edge->vertices_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << vertex->id_;
        }
        out << endl;
    }

    out << "polygons ";
    out << left << setw(12) << polygons_.size();
    out << endl;
    for (auto polygon : polygons_) {
        out << left << setw(6) << polygon->id_;
        for (auto edge : polygon->edges_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << edge->id_;
        }
        out << endl;
    }

    out << "cells ";
    out << left << setw(12) << cells_.size();
    out << endl;
    for (auto cell : cells_) {
        out << left << setw(6) << cell->id_;
        for (auto polygon : cell->polygons_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << polygon->id_;
        }
        out << endl;
    }
    out << endl;
    out << "links ";
    out << left << setw(12) << links_.size();
    out << endl;
    for (auto link : links_) {
        out << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << link->polygon_->center_[2];
        out << endl;
        out << right << setw(12) << scientific << setprecision(5) << link->node_->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << link->node_->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << link->node_->position_[2];
        out << endl;
    }
    out << endl;
    out.close();
    return 0;
}
int     Run::dumpTopoTrueCell(){
    stringstream filename;
    filename << "topoTrueCell.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }

    out << "time ";
    out << left << setw(12) << simulation_time_;
    out << endl;


    std::vector<Cell*> RealCells;
    std::vector<Polygon*> RealPolygons;
    std::vector<Edge*> RealEdges;
    std::vector<Vertex*> RealVertices;
    for(auto vertex:vertices_){
        if(vertex->type_>0){
            RealVertices.push_back(vertex);
        }
    }
    for(auto edge:edges_){
        if(edge->type_>0){
            RealEdges.push_back(edge);
        }
    }
    for(auto polygon:polygons_){
        if(polygon->type_>0){
            RealPolygons.push_back(polygon);
        }
    }
    for(auto cell:cells_){
        if(cell->type_>0){
            RealCells.push_back(cell);
        }
    }
    out << "vertices ";
    out << left << setw(12) << RealVertices.size();
    out << endl;
    for (auto vertex : RealVertices) {
        out << left << setw(6) << vertex->id_;
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[2];
        out << endl;
    }

    out << "edges ";
    out << left << setw(12) <<RealEdges.size();
    out << endl;
    for (auto edge : RealEdges) {
        out << left << setw(6) << edge->id_;
        for (auto vertex : edge->vertices_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << vertex->id_;
        }
        out << endl;
    }

    out << "polygons ";
    out << left << setw(12) << RealPolygons.size();
    out << endl;
    for (auto polygon : RealPolygons) {
        out << left << setw(6) << polygon->id_;
        for (auto edge : polygon->edges_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << edge->id_;
        }
        out << endl;
    }

    out << "cells ";
    out << left << setw(12) << RealCells.size();
    out << endl;
    for (auto cell : RealCells) {
        out << left << setw(6) << cell->id_;
        for (auto polygon : cell->polygons_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << polygon->id_;
        }
        out << endl;
    }
    out << endl;
    out.close();
    return 0;
}
int     Run::dumpECMtopoShear(){
    stringstream filename;
    filename << "ECMtopoShear.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }

    out << "time ";
    out << left << setw(12) << count_shear;
    out << endl;
    out << "nodes ";
    out << left << setw(12) << nodes_.size();
    out << endl;
    for (auto node : nodes_) {
        out << left << setw(6) << node->id_;
        out << " " << right << setw(12) << scientific << setprecision(5) << node->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << node->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << node->position_[2];
        out << endl;
    }
    out << "fibers ";
    out << left << setw(12) << fibers_.size();
    out << endl;
    for (auto fiber : fibers_) {
        out << left << setw(6) << fiber->id_;
        for (auto node : fiber->nodes_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << node->id_;
        }
        out << endl;
    }
    out << endl;
    out.close();
    return 0;
}

int     Run::loadSurrogate(const std::string& modelPath, const std::string& normStatsPath) {
    surrogate_ = new Surrogate();
    int ret = surrogate_->loadModel(modelPath, normStatsPath);
    if (ret == 0) {
        useSurrogate_ = true;
        cout << "[Run] AI surrogate enabled." << endl;
    } else {
        delete surrogate_;
        surrogate_ = nullptr;
        useSurrogate_ = false;
        cerr << "[Run] Failed to load AI surrogate." << endl;
    }
    return ret;
}

int Run::dumpCellStateCSV(int shear_step) {
    stringstream filename;
    filename << "cell_state_shear_" << setw(2) << setfill('0') << shear_step << ".csv";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        return 1;
    }

    // Ensure geometry and derived quantities are fresh
    updateGeoinfo();
    updateCellShapeIndex();
    updatePolygonCells();
    updateVertexCells();
    updateEdgeCells();
    volume_->updateVolume();
    volume_->updatePressure();
    for (auto polygon : polygons_) {
        polygon->updateArea();
    }
    interface_->updateTension();

    // Pre-accumulate link forces per cell
    unordered_map<long int, array<double, 3>> cellLinkForce;
    unordered_map<long int, int> cellLinkCount;
    for (auto cell : cells_) {
        cellLinkForce[cell->id_] = {0., 0., 0.};
        cellLinkCount[cell->id_] = 0;
    }

    for (auto link : links_) {
        Polygon* poly = link->polygon_;
        if (!poly) continue;
        Node* node = link->node_;
        // Find real cell(s) associated with this polygon
        for (auto c : poly->cells_) {
            if (c->type_ > 0) {
                double dx[3];
                dx[0] = node->position_[0] - poly->center_[0];
                dx[1] = node->position_[1] - poly->center_[1];
                dx[2] = node->position_[2] - poly->center_[2];
                box_->resetDistance(dx);
                double l = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
                double Fabs = fiberLink_->ks_ * (-1. + link->l0_ / l);
                double FPolygon[3];
                FPolygon[0] = (-1.0) * Fabs * dx[0];
                FPolygon[1] = (-1.0) * Fabs * dx[1];
                FPolygon[2] = (-1.0) * Fabs * dx[2];
                cellLinkForce[c->id_][0] += FPolygon[0];
                cellLinkForce[c->id_][1] += FPolygon[1];
                cellLinkForce[c->id_][2] += FPolygon[2];
                cellLinkCount[c->id_]++;
            }
        }
    }

    out << "cell_id,type,volume,pressure,shape_index,center_x,center_y,center_z,";
    out << "surface_area,n_neighbors,n_boundary_faces,n_links,";
    out << "total_link_force_x,total_link_force_y,total_link_force_z,";
    out << "mean_tension,mean_empty_tension,shear_step\n";

    for (auto cell : cells_) {
        if (cell->type_ <= 0) continue; // skip emptySpace and ghost cells

        // Compute centroid (same logic as dumpCellCenter)
        double center[3] = {0., 0., 0.};
        double reference[3];
        for (int m = 0; m < 3; m++) {
            reference[m] = cell->vertices_[0]->position_[m];
        }
        for (auto vertex : cell->vertices_) {
            double dx[3];
            for (int m = 0; m < 3; m++) {
                dx[m] = vertex->position_[m] - reference[m];
            }
            box_->resetDistance(dx);
            for (int m = 0; m < 3; m++) {
                center[m] += dx[m];
            }
        }
        for (int m = 0; m < 3; m++) {
            center[m] = center[m] / cell->vertices_.size() + reference[m];
        }
        box_->resetPosition(center);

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

        out << cell->id_ << "," << cell->type_ << "," << cell->volume_ << "," << cell->pressure_ << ","
            << cell->shapeIndex_ << "," << center[0] << "," << center[1] << "," << center[2] << ","
            << surfaceArea << "," << nNeighbors << "," << nBoundaryFaces << "," << nLinks << ","
            << lf[0] << "," << lf[1] << "," << lf[2] << ","
            << meanTension << "," << meanEmptyTension << "," << shear_step << "\n";
    }

    out.close();
    return 0;
}

int     Run::checkLinkerLengthsBelowRC() {
    if (!contact_) {
        cout << "Contact module not initialized!" << endl;
        return -1;
    }
    
    double rc = contact_->rc_;
    int countBelowRC = 0;
    
    for (auto link : links_) {
        double dx[3];
        dx[0] = link->node_->position_[0] - link->polygon_->center_[0];
        dx[1] = link->node_->position_[1] - link->polygon_->center_[1];
        dx[2] = link->node_->position_[2] - link->polygon_->center_[2];
        double length = sqrt(dx[0]*dx[0] + dx[1]*dx[1] + dx[2]*dx[2]);
        
        if (length < rc) {
            countBelowRC++;
            cout << "Linker " << link->node_->id_ << "-" << link->polygon_->id_ 
                 << " length " << length << " < rc " << rc << endl;
        }
    }
    
    cout << "Total linkers below rc: " << countBelowRC << " / " << links_.size() << endl;
    return countBelowRC;
}

int     Run::dumpContactPairs() {
    if (!contact_) {
        cout << "Contact module not initialized!" << endl;
        return -1;
    }
    
    stringstream filename;
    filename << setw(7) << setfill('0') << (long int)(floor(simulation_time_+0.01*dt_)) << ".contact.vtk";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        return -1;
    }

    out << "# vtk DataFile Version 2.0" << endl;
    out << "contact pairs" << endl;
    out << "ASCII" << endl;
    out << "DATASET POLYDATA" << endl;
    
    std::vector<double*> allPoints;
    std::unordered_map<Node*, int> nodeIdMap;
    
    for (auto pair : contact_->nTFPairs_) {
        if (nodeIdMap.find(pair->slave_) == nodeIdMap.end()) {
            nodeIdMap[pair->slave_] = allPoints.size();
            allPoints.push_back(pair->slave_->position_);
        }
    }
    for (auto pair : contact_->eTEPairs_) {
        if (nodeIdMap.find(pair->slaveNode1_) == nodeIdMap.end()) {
            nodeIdMap[pair->slaveNode1_] = allPoints.size();
            allPoints.push_back(pair->slaveNode1_->position_);
        }
        if (nodeIdMap.find(pair->slaveNode2_) == nodeIdMap.end()) {
            nodeIdMap[pair->slaveNode2_] = allPoints.size();
            allPoints.push_back(pair->slaveNode2_->position_);
        }
    }
    
    for (auto pair : contact_->nTFPairs_) {
        double* center = new double[3];
        center[0] = 0.5 * (pair->master_->v1_->position_[0] + pair->master_->v2_->position_[0]);
        center[1] = 0.5 * (pair->master_->v1_->position_[1] + pair->master_->v2_->position_[1]);
        center[2] = 0.5 * (pair->master_->v1_->position_[2] + pair->master_->v2_->position_[2]);
        allPoints.push_back(center);
    }
    
    for (auto pair : contact_->eTEPairs_) {
        double* center = new double[3];
        center[0] = 0.5 * (pair->master_->vertices_[0]->position_[0] + pair->master_->vertices_[1]->position_[0]);
        center[1] = 0.5 * (pair->master_->vertices_[0]->position_[1] + pair->master_->vertices_[1]->position_[1]);
        center[2] = 0.5 * (pair->master_->vertices_[0]->position_[2] + pair->master_->vertices_[1]->position_[2]);
        allPoints.push_back(center);
    }
    
    out << "POINTS " << allPoints.size() << " double" << endl;
    for (auto pt : allPoints) {
        out << right << setw(12) << scientific << setprecision(5) << pt[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << pt[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << pt[2];
        out << endl;
    }
    out << endl;
    
    int nLines = contact_->nTFPairs_.size() + contact_->eTEPairs_.size();
    out << "LINES " << nLines << " " << 3 * nLines << endl;
    
    int masterIndex = nodeIdMap.size();
    for (auto pair : contact_->nTFPairs_) {
        out << left << setw(6) << 2;
        out << " " << left << setw(6) << nodeIdMap[pair->slave_];
        out << " " << left << setw(6) << masterIndex++;
        out << endl;
    }
    
    for (auto pair : contact_->eTEPairs_) {
        out << left << setw(6) << 2;
        out << " " << left << setw(6) << nodeIdMap[pair->slaveNode1_];
        out << " " << left << setw(6) << masterIndex++;
        out << endl;
    }
    
    for (size_t i = nodeIdMap.size(); i < allPoints.size(); i++) {
        delete[] allPoints[i];
    }
    
    out.close();
    return 0;
}

int     Run::dumpTopoTrueCellShear(){
    stringstream filename;
    filename << "topoTrueCellShear.txt";
    ofstream out(filename.str().c_str(), std::ios_base::app);
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }

    out << "time ";
    out << left << setw(12) << count_shear;
    out << endl;
    std::vector<Cell*> RealCells;
    std::vector<Polygon*> RealPolygons;
    std::vector<Edge*> RealEdges;
    std::vector<Vertex*> RealVertices;
    for(auto vertex:vertices_){
        if(vertex->type_>0){
            RealVertices.push_back(vertex);
        }
    }
    for(auto edge:edges_){
        if(edge->type_>0){
            RealEdges.push_back(edge);
        }
    }
    for(auto polygon:polygons_){
        if(polygon->type_>0){
            RealPolygons.push_back(polygon);
        }
    }
    for(auto cell:cells_){
        if(cell->type_>0){
            RealCells.push_back(cell);
        }
    }
    out << "vertices ";
    out << left << setw(12) << RealVertices.size();
    out << endl;
    for (auto vertex : RealVertices) {
        out << left << setw(6) << vertex->id_;
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertex->position_[2];
        out << endl;
    }

    out << "edges ";
    out << left << setw(12) <<RealEdges.size();
    out << endl;
    for (auto edge : RealEdges) {
        out << left << setw(6) << edge->id_;
        for (auto vertex : edge->vertices_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << vertex->id_;
        }
        out << endl;
    }

    out << "polygons ";
    out << left << setw(12) << RealPolygons.size();
    out << endl;
    for (auto polygon : RealPolygons) {
        out << left << setw(6) << polygon->id_;
        for (auto edge : polygon->edges_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << edge->id_;
        }
        out << endl;
    }

    out << "cells ";
    out << left << setw(12) << RealCells.size();
    out << endl;
    for (auto cell : RealCells) {
        out << left << setw(6) << cell->id_;
        for (auto polygon : cell->polygons_) {
            out << " " << right << setw(12) << scientific << setprecision(5) << polygon->id_;
        }
        out << endl;
    }
    out << endl;
    out.close();
    return 0;
}


int     Run::dumpQ2AnimationShear(){
    updatePolygonVertices();
    //////////////////////////////////////////////////////////////////////////////////////
    stringstream filename;
    filename << setw(7) << setfill('0') << (long int)(floor(count_shear)) << ".Q2Shear.vtk";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "# vtk DataFile Version 2.0" << endl;
    out << "polydata" << endl;
    out << "ASCII" << endl;
    out << "DATASET POLYDATA" << endl;
    out << "POINTS " << vertices_.size() << " double" << endl;
    for (long int i = 0; i < vertices_.size(); i++) {
        // reset vertex id for dumping polygons
        vertices_[i]->dumpID_ = i;
        out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
        out << endl;
    }
    out << endl;
    updatePolygonVertices();
    long int Npolygons = 0;
    long int NpolygonVertices = 0;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            Npolygons++;
            NpolygonVertices += polygons_[i]->vertices_.size();
        }
    }
    out << "POLYGONS " << Npolygons << " " << Npolygons + NpolygonVertices << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            out << left << setw(6) << polygons_[i]->vertices_.size();
            for (int j = 0; j < polygons_[i]->vertices_.size(); j++) {
                out << " " << left << setw(6) << polygons_[i]->vertices_[j]->dumpID_;
            }
            out << endl;
        }
    }
    out << endl;
    out << "CELL_DATA " << Npolygons << endl;
    out << "SCALARS type double" << endl;
    out << "LOOKUP_TABLE default" << endl;
    out << std::fixed << std::setprecision(5);
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            if (polygons_[i]->type_==1){
                out << (polygons_[i]->cells_[1]->Qn+polygons_[i]->cells_[0]->Qn)/2<< endl;
            }
            else{
                if(polygons_[i]->cells_[0]->type_==0){
                    out <<polygons_[i]->cells_[1]->Qn << endl;
                }
                else{
                    out << polygons_[i]->cells_[0]->Qn << endl;
                }
            }
        }
    }
    out << endl;
    out.close();
    return 0;
}
int     Run::dumpQ2Animation(){
    if (!initialflag){
        return 0.;
    }
    updatePolygonVertices();
    //////////////////////////////////////////////////////////////////////////////////////
    stringstream filename;
    filename << setw(7) << setfill('0') << (long int)(floor(simulation_time_)) << ".Q2Anime.vtk";
    ofstream out(filename.str().c_str());
    if (!out.is_open()) {
        cout << "Error opening output file " << filename.str().c_str() << endl;
        exit(1);
    }
    out << "# vtk DataFile Version 2.0" << endl;
    out << "polydata" << endl;
    out << "ASCII" << endl;
    out << "DATASET POLYDATA" << endl;
    out << "POINTS " << vertices_.size() << " double" << endl;
    for (long int i = 0; i < vertices_.size(); i++) {
        // reset vertex id for dumping polygons
        vertices_[i]->dumpID_ = i;
        out << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[0];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[1];
        out << " " << right << setw(12) << scientific << setprecision(5) << vertices_[i]->position_[2];
        out << endl;
    }
    out << endl;
    updatePolygonVertices();
    long int Npolygons = 0;
    long int NpolygonVertices = 0;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            Npolygons++;
            NpolygonVertices += polygons_[i]->vertices_.size();
        }
    }
    out << "POLYGONS " << Npolygons << " " << Npolygons + NpolygonVertices << endl;
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            out << left << setw(6) << polygons_[i]->vertices_.size();
            for (int j = 0; j < polygons_[i]->vertices_.size(); j++) {
                out << " " << left << setw(6) << polygons_[i]->vertices_[j]->dumpID_;
            }
            out << endl;
        }
    }
    out << endl;
    out << "CELL_DATA " << Npolygons << endl;
    out << "SCALARS type double" << endl;
    out << "LOOKUP_TABLE default" << endl;
    out << std::fixed << std::setprecision(5);
    for (long int i = 0; i < polygons_.size(); i++) {
        if (polygons_[i]->type_ > 0 && !polygons_[i]->crossBoundary()) {
            if (polygons_[i]->type_==1){
                out << (polygons_[i]->cells_[1]->Qn+polygons_[i]->cells_[0]->Qn)/2<< endl;
            }
            else{
                if(polygons_[i]->cells_[0]->type_==0){
                    out <<polygons_[i]->cells_[1]->Qn << endl;
                }
                else{
                    out << polygons_[i]->cells_[0]->Qn << endl;
                }
            }
        }
    }
    out << endl;
    out.close();
    return 0;
}