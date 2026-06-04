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

#ifndef RUN_H_INCLUDED
#define RUN_H_INCLUDED

class Run;
#include "Surrogate.h"
#include <vector>
#include <array>
#include <sstream>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../Vertex/Vertex.h"
#include "../Edge/Edge.h"
#include "../Polygon/Polygon.h"
#include "../Cell/Cell.h"
#include "../Energy/Volume.h"
#include "../Energy/Interface.h"
#include "../Reconnection/Reconnection.h"
#include "../ECM/Node.h"
#include "../ECM/Fiber.h"
#include "../ECM/Link.h"
#include "../Energy/FiberElasticity.h"
#include "../Energy/FiberLink.h"
#include "../Contact/Contact.h"

#include "Box.h"

class Run {
  public:
    double  cell_ff;
    double  cell_vv;
    double  cell_power;
    int     count_cell_power;
    int   cellcount;
    double link_ff;
    double  dt_;    // integration time step
    double  dtr_;   // time interval of network reconnection
    double  dte_;   // time interval of updating empty cells dynamics
    double  mu_;   // inverse damping coefficient of vertex
    double  kB_;
    double  temperature_;
    int     NCell_;
    double  realforce;
    int    innerSize;
    double pullForce_;
    double pullxMax_;
    double pullStartTime_;
    double pullxSelect_;
    double  simulation_time_;
    
    double   t_start_;
    double   t_end_;
    long int count_dump_;
    double   dump_period_;
    long int count_log_;
    double   log_period_;
    double   halfwidth_;
    long int count_reconnect_;
    long int count_vertices_;
    long int count_edges_;
    long int count_polygons_;
    long int count_cells_;
    int count_links_update;
    double fiber_force_min ;
    double cell_force_min ;
    bool dumpflag1;
    bool dumpflag2;
    bool dumpflag3;
    bool dumpflag4;
    bool dumpflag5;
    bool dumpflag6;
    bool dumpflag7;
    bool dumpflag8;
    bool dumpflag9;
    bool dumpflag10;
    bool dumpflag11;
    bool dumpflag12;
    bool dumpflag13;
    bool dumpflag14;
    
    bool initialflag;
    int mass;
    int  count_shear;
    double minDiff;
    double FIRE_dtmax;
    // ECM force-velocity projections.
    double   ff;
    double   FIRE_power;
    double   vv;

    double   Fiber_ff;
    double   Fiber_power;
    double   Fiber_vv;

    bool     shrinkFlag;
    bool     useSurrogate_;
    Surrogate * surrogate_;
    double   link_length;
    double   force_multiple;
    double   FiberMaxForce_;
    double   CellMaxForce_;
    double   MaxVelocity_;
    double   offCenterRadius;
    double   aimLength;
    int      iter;
    Vertex * MaxVertex;
    Cell * emptySpace_;
    Volume * volume_;
    Interface * interface_;
    FiberElasticity * fiberElasticity_;
    FiberLink * fiberLink_;
//    Contact * contact_;
    Reconnection * reconnection_;
    Box * box_;
    Contact * contact_;
    std::stringstream verboseReconnection_;

    std::vector<Vertex *> vertices_;
    std::vector<Edge *> edges_;
    std::vector<Polygon *> polygons_;
    std::vector<Cell *> cells_;
    std::vector<Node *> nodes_;
    std::vector<Fiber *> fibers_;
    std::vector<Link *> links_;
    std::vector<Polygon *> boundaryPolygons_;
    std::vector<Edge *> boundaryEdges_;

    // ========== PARALLELIZATION: THREAD-PRIVATE FORCE BUFFERS ==========
    // Each outer vector index is a thread ID.
    // Each inner vector is indexed by entity->index_ (rebuilt after topology changes).
    std::vector<std::vector<std::array<double, 3>>> threadVolumeForces_;
    std::vector<std::vector<std::array<double, 3>>> threadInterfaceForces_;
    std::vector<std::vector<std::array<double, 3>>> threadLinkVertexForces_;
    std::vector<std::vector<std::array<double, 3>>> threadLinkNodeForces_;
    std::vector<std::vector<std::array<double, 2>>> threadPolygonTensions_;  // {tension_, emptyTension_}

    int initializeThreadBuffers();
    int rebuildIndexMaps();
    int reduceVolumeForces();
    int reduceInterfaceForces();
    int reduceLinkForces();
    int reducePolygonTensions();
    // ===================================================================

    Vertex * deepCopyVertex(Vertex *);
    Edge * deepCopyEdge(Edge *);
    Polygon * deepCopyPolygon(Polygon *);

    Run();
    int     start();
    int     updatePolygonVertices();
    int     updatePolygonCells();
    int     updateCellVertices();
    int     updateCellShapeIndex();
    int     updateVertexEdges();
    int     updateVertexCells();
    int     updateEdgeCells();
    int     updateGeoinfo();
    int     updateEmptyCells();
    int     updateVerticesVelocity();
    int     updateVerticesPosition();
    int     updateNodesVelocity();
    int     updateNodesPosition();
    int     updateEdgePolygon();
    int     updateEdgeVertices();

    int     initializeLinks();
    int     checkLinks();
    int     updateLinks();
    int     deleteVertex(Vertex *);
    int     deleteEdge(Edge *);
    int     deletePolygon(Polygon *);
    Edge *  addEdge(Vertex *, Vertex *);
    int     dumpConfigurationVtk();
    int     dumpconfigurationVtkShear();
    int     dumpCellCenter();
    int     dumpCellShapeIndex();
    int     dumpCellVolume();
    int     dumpTopo();
    int     dumpReconnection();
    int     doc();
    int     FIREupdateVerticesVelocity(double FIRE_dt);
    int     FIREupdateVerticesPosition(double FIRE_dt, int iter);
    int     FIREupdateNodesVelocity(double FIRE_dt);
    int     FIREupdateNodesPosition(double FIRE_dt);
    void    shearing(int);
    void    setFixedNodes(int);
    int     dumpFiberEnergy();
    int     dumpCellEnergy();
    int     removeCenterVelovity(double);
    int     dumpForce();
    int     dumptopology();
    int     dumpEdgeLength();
    int     checklinks2();
    int     calculateDirection(Polygon *, Node *);
    int     CompleteFIRE(double);
    int     FIREupdateVerticesVelocity2(double);
    int     doc2();
    int     FIREupdateVerticesPosition2(double, int);
    int     overdampedMotion();
    int     dumpmaxvertex();
    int     dumpLinkedPolygons();
/////////////////
    int     FiberCellInteraction();
    int     Energyminimize();
/////////////////
    int     initializeNeighbors();
    double  updateNeighbors();
    int     dumpQn();
    int     dumpQnShear();

    int     dumpShearCondition();

    int     labelCell();
    int     moveCell();
    int     markcells();
    int     dumpMarkedCells();

    int     dumpS0();
    int     dumpS0_shear();
    int     dumpS0color();
    int     dumpS0color_shear();

    int     record();

    void    RecordPresentState();

    void    RecordTeminal();

    int     dumpLinksNumber();

    int     dumpTopoShear();

    int     dumpTopoTrueCell();

    int     dumpTopoTrueCellShear();

    int     dumpQ2Animation();

    int     dumpQ2AnimationShear();

    int     dumpNeigborsMAP();
    int     dumpECMtopoShear();
    int     dumpCellStateCSV(int shear_step);
    int     loadSurrogate(const std::string& modelPath, const std::string& normStatsPath);
    int     shrinkLinks();
    int     checkLinkerLengthsBelowRC();
    int     dumpContactPairs();
    int     dumpEnergy();
    // Energy minimization helper functions
    bool    initializeEnergyMinimizationParameters();
    void    calculateInnerSize();
    void    printSimulationHeaders();
    double  calculateCellRadius();
    void    updateMinimizationForces();
    void    updateMinimizationVelocities();
    void    updateMinimizationEnergies();
    void    updateMinimizationPositions();
    bool    checkEnergyEquilibrium(double currentEnergy, double& lastEnergy, int& equilibriumCount);
    void    performReconnectionStep(int iterationCount);
};

#endif
