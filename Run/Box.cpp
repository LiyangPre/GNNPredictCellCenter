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
#include "Box.h"

using namespace std;

Box::Box(Run * run) {
    run_ = run;
}

int     Box::resetPosition(double * r) {
    // if (fabs(r[0]) > 1e6) {
    //     printf("sad  ""%e\n",r[0]);
    // }
    // if (fabs(r[1]) > 1e6) {
    //     printf("%e\n",r[1]);
    // }
    // if (fabs(r[2]) > 1e6) {
    //     printf("%e\n",r[2]);
    // }
    for (int i = 0; i < 3; i++) {
        if (boundaryCondition_[i]) {
            r[i] = r[i] - size_[i] * floor((r[i] + size_[i] / 2.0) / size_[i]);
        }
    }

    return 0;
}

int     Box::resetDistance(double * dx) {
    for (int i = 0; i < 3; i++) {
        if (boundaryCondition_[i]) {
            while (dx[i] > size_[i] / 2.0) {
                dx[i] = dx[i] - size_[i];
            }
            while (dx[i] < (-1.0) * size_[i] / 2.0) {
                dx[i] = dx[i] + size_[i];
            }
        }
    }

    return 0;
}
int     Box::resetPosition2(double * r) {
    for (int i = 0; i < 3; i++) {
        if (boundaryCondition2_[i]) {
            r[i] = r[i] - fiberbox[i] * floor((r[i] + fiberbox[i] / 2) / fiberbox[i] );
        }
    }

    return 0;
}

int     Box::resetDistance2(double * dx) {
    for (int i = 0; i < 3; i++) {
        if (boundaryCondition2_[i]) {
            while (dx[i] > fiberbox[i] / 2.0) {
                dx[i] = dx[i] - fiberbox[i];
            }
            while (dx[i] < (-1.0) * fiberbox[i] / 2.0) {
                dx[i] = dx[i] + fiberbox[i];
            }
        }
    }

    return 0;
}
bool Box::crossBoundary(double *x1, double *x0) {
    for (int i = 0; i < 3; i++) {
        if (boundaryCondition2_[i]) {
            if (fabs(x1[i] - x0[i]) > fiberbox[i]/2.0) {
                return true;
            }
        }
    }

    return false;
}