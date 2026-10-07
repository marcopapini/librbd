/*
 *  Component: rbdbdd.h
 *  RBD Binary Decision Diagram implementation
 *
 *  librbd - Reliability Block Diagrams evaluation library
 *  Copyright (C) 2020-2026 by Marco Papini <papini.m@gmail.com>
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Affero General Public License as published
 *  by the Free Software Foundation, either version 3 of the License, or
 *  any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Affero General Public License for more details.
 *
 *  You should have received a copy of the GNU Affero General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef RBDBDD_H
#define RBDBDD_H


#ifdef  __cplusplus
extern "C" {
#endif


#include "rbd.h"


#define BDD_TERMINAL_0      0               /* Terminal node 0 - FALSE */
#define BDD_TERMINAL_1      1               /* Terminal node 1 - TRUE */
#define BDD_NUM_TERMINAL    2               /* A BDD has two terminal nodes */


struct bddnode
{
    unsigned int var;                       /* BDD Variable identifier */
    int high;                               /* Index of child BDD Node when current Variable is HIGH */
    int low;                                /* Index of child BDD Node when current Variable is LOW */
    int next;                               /* Index of next BDD Node in Hash Table */
};

struct bddvar
{
    char *name;                             /* Variable name */
    unsigned int index;                     /* Index of current BDD Variable */
    unsigned int varId;                     /* Variable identifier */
    double *reliability;                    /* Reliability array of current BDD Variable */
    int next;                               /* Index of next BDD Variable in Hash Table */
};

struct bddcacheentry
{
    int i;                                  /* Index of IF BDD Node */
    int t;                                  /* Index of THEN BDD Node */
    int e;                                  /* Index of ELSE BDD Node */
    int res;                                /* Index of result BDD Node */
};

struct bdd
{
    int root;                               /* Index of BDD Node acting as root */

    struct bddnode *nodes;                  /* Array of BDD Nodes */
    unsigned int numNodes;                  /* Current number of BDD Nodes */
    unsigned int maxNodes;                  /* Current capacity of BDD Nodes */
    unsigned int stepNodes;                 /* Step to resize BDD Nodes array if needed */
    int *uniqueTable;                       /* Unique Hash Table */
    unsigned int uniqueTableSize;           /* Size of Unique Hash Table */

    struct bddvar *vars;                    /* Array of BDD Variables */
    unsigned int numVars;                   /* Current number of BDD Variables */
    unsigned int maxVars;                   /* Current capacity of BDD Variables */
    int *varTable;                          /* Variables Hash Table */
    unsigned int varTableSize;              /* Size of Variables Hash Table */

    struct bddcacheentry *opCache;          /* BDD ITE cache */
    unsigned int cacheSize;                 /* Size of BDD ITE cache */
};


/**
 * bddInit
 *
 * Initialize the BDD Manager
 *
 * Description:
 *  This function initializes the BDD Manager
 *
 * Input:
 *      unsigned int initialNodes
 *      unsigned int cacheSize
 *
 * Output:
 *      None
 *
 * Parameters:
 *      initialNodes: Initial number of BDD Nodes
 *      cacheSize: Number of elements in BDD cache
 *
 * Return (struct bdd *):
 *  The initialized BDD Manager if successful, NULL otherwise
 */
EXTERN struct bdd *bddInit(unsigned int initialNodes, unsigned int cacheSize);

/**
 * bddFree
 *
 * Free the BDD Manager
 *
 * Input:
 *      struct bdd *bdd
 *
 * Output:
 *      struct bdd *bdd
 *
 * Description:
 *  This function frees all the memory used by the provided BDD Manager
 *
 * Parameters:
 *      bdd: The BDD Manager to be freed
 */
EXTERN void bddFree(struct bdd *bdd);

/**
 * bddAddVar
 *
 * Add a BDD Variable to the BDD Manager
 *
 * Input:
 *      struct bdd *bdd
 *      const char *name
 *      double *reliability
 *
 * Output:
 *      struct bdd *bdd
 *
 * Description:
 *  This function inserts, if not existing, the requested BDD Variable
 *  into the provided BDD Manager, then returns the BDD Node associated
 *  with the BDD Variable
 *
 * Parameters:
 *      bdd: BDD Manager
 *      name: Variable name
 *      reliability: Reliability curve associated with the variable
 *
 * Return (int):
 *  The non-negative index of the BDD Node associated with the BDD Variable
 *  if successful, -1 otherwise
 */
EXTERN int bddAddVar(struct bdd *bdd, const char *name, double *reliability);

/**
 * bddIte
 *
 * Evaluate the IF-THEN-ELSE operator exploiting the BDD Manager
 *
 * Input:
 *      struct bdd *mgr
 *      int i
 *      int t
 *      int e
 *
 * Output:
 *      struct bdd *mgr
 *
 * Description:
 *  This function evaluates the IF-THEN-ELSE operation
 *
 * Parameters:
 *      mgr: The BDD Manager
 *      i: Index of the IF condition
 *      t: Index of the THEN condition
 *      e: Index of the ELSE condition
 *
 * Return (int):
 *  The non-negative index of the BDD Node associated with the IF-THEN-ELSE
 *  if successful, -1 otherwise
 */
EXTERN int bddIte(struct bdd *bdd, int i, int t, int e);

/**
 * rbdBdd
 *
 * Compute reliability of a RBD system using Binary Decision Diagram (BDD)
 *
 * Input:
 *      struct bdd *bdd
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a RBD system
 *  through the usage of the Binary Decision Diagram (BDD)
 *
 * Parameters:
 *      bdd: the Binary Decision Diagram (BDD)
 *      output: this array contains the reliabilities of the RBD system computed at
 *                      the provided time instants
 *      numTimes: number of time instants over which the RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdBdd(struct bdd *bdd, double *output, unsigned int numTimes);


#ifdef  __cplusplus
}
#endif


#endif /* RBDBDD_H */
