/*
 *  Component: rbd.h
 *  RBD library APIs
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

#ifndef RBD_H_
#define RBD_H_


#ifdef  __cplusplus
extern "C" {
#endif


#define RBD_BRIDGE_COMPONENTS       5       /* Number of components in Bridge RBD block */
#define RBD_HOT_STANDBY_COMPONENTS  3       /* Number of components in Hot Stand-by RBD block */
#define RBD_COLD_STANDBY_COMPONENTS 3       /* Number of components in Cold Stand-by RBD block */
#define RBD_WARM_STANDBY_COMPONENTS 3       /* Number of components in Warm Stand-by RBD block */
#define RBD_FDEP_COMPONENTS         2       /* Number of components in F-DEP RBD block */
#define RBD_PDEP_COMPONENTS         2       /* Number of components in P-DEP RBD block */
#define RBD_LOAD_SHARING_COMPONENTS 2       /* Number of components in Load Sharing RBD block */


/* Declare extern symbols */
#if   defined(_MSC_VER)
#if   defined(COMPILE_DLL)
#define EXTERN          extern __declspec(dllexport)
#elif defined(COMPILE_LIB)      || defined(LINK_TO_LIB)
#define EXTERN          extern
#else
#define EXTERN          extern __declspec(dllimport)
#endif
#else
#define EXTERN          extern
#endif


/**
 * rbdSeriesGeneric
 *
 * Compute reliability of a generic Series RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a generic Series RBD system,
 *  i.e. a system for which the components are not identical
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of Series RBD
 *                      system and T is the number of time instants
 *      output: this array contains the reliabilities of Series RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Series RBD system (N)
 *      numTimes: number of time instants over which Series RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdSeriesGeneric(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes);

/**
 * rbdSeriesIdentical
 *
 * Compute reliability of an identical Series RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of an identical Series RBD system,
 *  i.e. a system for which the components are identical
 *
 * Parameters:
 *      reliabilities: this array contains the input reliabilities of all components
 *                      at the provided time instants
 *      output: this array contains the reliabilities of Series RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Series RBD system
 *      numTimes: number of time instants over which Series RBD shall be computed
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdSeriesIdentical(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes);

/**
 * rbdParallelGeneric
 *
 * Compute reliability of a generic Parallel RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a generic Parallel RBD system,
 *  i.e. a system for which the components are not identical
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of Parallel RBD
 *                      system and T is the number of time instants
 *      output: this array contains the reliabilities of Parallel RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Parallel RBD system (N)
 *      numTimes: number of time instants over which Parallel RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdParallelGeneric(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes);

/**
 * rbdParallelIdentical
 *
 * Compute reliability of an identical Parallel RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of an identical Parallel RBD system,
 *  i.e. a system for which the components are identical
 *
 * Parameters:
 *      reliabilities: this array contains the input reliabilities of all components
 *                      at the provided time instants
 *      output: this array contains the reliabilities of Parallel RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Parallel RBD system
 *      numTimes: number of time instants over which Parallel RBD shall be computed
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdParallelIdentical(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes);

/**
 * rbdKooNGeneric
 *
 * Compute reliability of a generic KooN (K-out-of-N) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned char minComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a generic KooN (K-out-of-N) RBD system,
 *  i.e. a system for which the components are not identical
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of KooN RBD
 *                      system and T is the number of time instants
 *      output: this array contains the reliabilities of KooN RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in KooN RBD system (N)
 *      minComponents: minimum number of components required by KooN RBD system (K)
 *      numTimes: number of time instants over which KooN RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdKooNGeneric(double *reliabilities, double *output, unsigned char numComponents, unsigned char minComponents, unsigned int numTimes);

/**
 * rbdKooNIdentical
 *
 * Compute reliability of an identical KooN (K-out-of-N) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned char minComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of an KooN (K-out-of-N) RBD system,
 *  i.e. a system for which the components are identical
 *
 * Parameters:
 *      reliabilities: this array contains the input reliabilities of all components
 *                      at the provided time instants
 *      output: this array contains the reliabilities of KooN RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in KooN RBD system (N)
 *      minComponents: minimum number of components required by KooN RBD system (K)
 *      numTimes: number of time instants over which KooN RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdKooNIdentical(double *reliabilities, double *output, unsigned char numComponents, unsigned char minComponents, unsigned int numTimes);

/**
 * rbdBridgeIdentical
 *
 * Compute reliability of an identical Bridge RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of an identical Bridge RBD system,
 *  i.e. a system for which the components are identical
 *
 * Parameters:
 *      reliabilities: this array contains the input reliabilities of all components
 *                      at the provided time instants
 *      output: this array contains the reliabilities of Bridge RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Bridge RBD system The number of
 *                      components in a Bridge RBD block must be equal to 5
 *      numTimes: number of time instants over which Bridge RBD shall be computed
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdBridgeIdentical(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes);

/**
 * rbdBridgeGeneric
 *
 * Compute reliability of a generic Bridge RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a generic Bridge RBD system,
 *  i.e. a system for which the components are not identical
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of Bridge RBD
 *                      system and T is the number of time instants
 *      output: this array contains the reliabilities of Bridge RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Bridge RBD system (N) The number of
 *                      components in a Bridge RBD block must be equal to 5
 *      numTimes: number of time instants over which Bridge RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdBridgeGeneric(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes);

/**
 * rbdHotStandby
 *
 * Compute reliability of a Hot Stand-by RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Hot Stand-by RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of Hot Stand-by RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the primary, the second one is the reserve and the third
 *                      one is the switch unit
 *      output: this array contains the reliabilities of Hot Stand-by RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Hot Stand-by RBD system (N). The number of
 *                      components in a Hot Stand-by RBD block must be equal to 3
 *      numTimes: number of time instants over which Hot Stand-by RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdHotStandby(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT);

/**
 * rbdColdStandby
 *
 * Compute reliability of a Cold Stand-by RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Cold Stand-by RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of Cold Stand-by RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the primary, the second one is the reserve and the third
 *                      one is the switch unit
 *      output: this array contains the reliabilities of Cold Stand-by RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Cold Stand-by RBD system (N). The number of
 *                      components in a Cold Stand-by RBD block must be equal to 3
 *      numTimes: number of time instants over which Cold Stand-by RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdColdStandby(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT);

/**
 * rbdWarmStandby
 *
 * Compute reliability of a Warm Stand-by RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double *activeStandby
 *      unsigned int numTimesActive
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Warm Stand-by RBD system
 *  under the Cumulative Exposure Model:
 *  - R_{WSP}(t) = R_pri(t) + \int_0^t f_pri(\tau) * R_swi(\tau) * R_act(t - \tau + u(\tau)) d\tau
 *  where u(\tau) is the equivalent active age such that R_act(u(\tau)) = R_warm(\tau)
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of the three T-length
 *                      curves at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N == 3 and T is the number of time instants.
 *                      Row 0 is the primary component, row 1 is the warm (dormant) standby
 *                      component, and row 2 is the switch unit
 *      output: this array contains the reliabilities of Warm Stand-by RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in Warm Stand-by RBD system (N). Must be equal to 3
 *      numTimes: number of time instants over which Warm Stand-by RBD shall be computed (T)
 *      activeStandby: this array contains the reliability curve of the standby component
 *                      in active mode over [0, numTimesActive), with numTimesActive >= numTimes.
 *                      It must be monotonically non-increasing and cover the full residual
 *                      lifetime horizon required by the equivalent ages of the warm curve
 *      numTimesActive: number of time instants of the activeStandby curve (\tilde{T} >= T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdWarmStandby(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes,
                          double *activeStandby, unsigned int numTimesActive, double deltaT);

/**
 * rbdLoadSharingGeneric
 *
 * Compute reliability of a generic 2-component Load Sharing (LSH) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double *singleRelA
 *      unsigned int numTimesSingleA
 *      double *singleRelB
 *      unsigned int numTimesSingleB
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a generic 2-component Load Sharing
 *  RBD system under the Cumulative Exposure Model:
 *  - R_{LSH}(t) = R_A^{(2)}(t) * R_B^{(2)}(t)
 *                 + \int_0^t f_A^{(2)}(\tau) * R_B^{(1)}(t - \tau + u_B(\tau)) d\tau
 *                 + \int_0^t f_B^{(2)}(\tau) * R_A^{(1)}(t - \tau + u_A(\tau)) d\tau
 *  where u_B(\tau) satisfies R_B^{(1)}(u_B(\tau)) = R_B^{(2)}(\tau) and
 *  u_A(\tau) satisfies R_A^{(1)}(u_A(\tau)) = R_A^{(2)}(\tau)
 *
 * Parameters:
 *      reliabilities: 2xT matrix of shared-load reliability curves at the provided time instants
 *                      (row 0 = R_A^{(2)}, row 1 = R_B^{(2)})
 *      output: array of length T filled with computed Load Sharing RBD reliabilities
 *      numComponents: number of components in Load Sharing RBD system (N). Must be equal to 2
 *      numTimes: number of time instants over which Load Sharing RBD shall be computed (T)
 *      singleRelA: reliability curve of component A under full (single-component) load R_A^{(1)}
 *                      over [0, numTimesSingleA), with numTimesSingleA >= numTimes
 *      numTimesSingleA: number of time instants of singleRelA (\tilde{T}_A >= T)
 *      singleRelB: reliability curve of component B under full (single-component) load R_B^{(1)}
 *                      over [0, numTimesSingleB), with numTimesSingleB >= numTimes
 *      numTimesSingleB: number of time instants of singleRelB (\tilde{T}_B >= T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdLoadSharingGeneric(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes,
        double *singleRelA, unsigned int numTimesSingleA, double *singleRelB, unsigned int numTimesSingleB, double deltaT);

/**
 * rbdLoadSharingIdentical
 *
 * Compute reliability of an identical 2-component Load Sharing (LSH) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double *singleRel
 *      unsigned int numTimesSingle
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of an identical 2-component Load Sharing
 *  RBD system under the Cumulative Exposure Model:
 *  - R_{LSH}(t) = (R^{(2)}(t))^2 + 2 * \int_0^t f^{(2)}(\tau) * R^{(1)}(t - \tau + u(\tau)) d\tau
 *  where u(\tau) satisfies R^{(1)}(u(\tau)) = R^{(2)}(\tau)
 *
 * Parameters:
 *      reliabilities: array of length T containing the shared-load reliability curve R^{(2)}
 *      output: array of length T filled with computed Load Sharing RBD reliabilities
 *      numComponents: number of components in Load Sharing RBD system (N). Must be equal to 2
 *      numTimes: number of time instants over which Load Sharing RBD shall be computed (T)
 *      singleRel: reliability curve under full (single-component) load R^{(1)} over
 *                      [0, numTimesSingle), with numTimesSingle >= numTimes
 *      numTimesSingle: number of time instants of singleRel (\tilde{T} >= T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdLoadSharingIdentical(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes,
        double *singleRel, unsigned int numTimesSingle, double deltaT);

/**
 * rbdPand
 *
 * Compute reliability of a Priority-AND (P-AND) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Priority-AND (P-AND) RBD system.
 *  The system fails if and only if all components fail in the exact order
 *  C_0 < C_1 < ... < C_{N-1}
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of P-AND RBD
 *                      system and T is the number of time instants, ordered according
 *                      to the failure priority sequence
 *      output: this array contains the reliabilities of P-AND RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in P-AND RBD system (N)
 *      numTimes: number of time instants over which P-AND RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdPand(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT);

/**
 * rbdFdep
 *
 * Compute reliability of a Functional Dependency (F-DEP) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Functional Dependency (F-DEP) RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of F-DEP RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the trigger, the second one is the dependent
 *      output: this array contains the reliabilities of F-DEP RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in F-DEP RBD system (N). The number of
 *                      components in a F-DEP RBD block must be equal to 2
 *      numTimes: number of time instants over which F-DEP RBD shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdFdep(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes);

/**
 * rbdPdep
 *
 * Compute reliability of a Probabilistic Dependency (P-DEP) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double prob
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Probabilistic Dependency (P-DEP) RBD system
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of P-DEP RBD
 *                      system and T is the number of time instants. The first component
 *                      identifies the trigger, the second one is the dependent
 *      output: this array contains the reliabilities of P-DEP RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in P-DEP RBD system (N). The number of
 *                      components in a P-DEP RBD block must be equal to 2
 *      numTimes: number of time instants over which P-DEP RBD shall be computed (T)
 *      prob: failure propagation probability in [0.0, 1.0]
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdPdep(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double prob);

/**
 * rbdSeq
 *
 * Compute reliability of a Sequence Enforcing (SEQ) RBD system
 *
 * Input:
 *      double *reliabilities
 *      unsigned char numComponents
 *      unsigned int numTimes
 *      double deltaT
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the reliabilities over time of a Sequence Enforcing (SEQ) RBD system,
 *  where components activate and can fail strictly in sequence C_0, C_1, ..., C_{N-1}
 *
 * Parameters:
 *      reliabilities: this matrix contains the input reliabilities of all components
 *                      at the provided time instants. The matrix shall be provided as
 *                      a NxT one, where N is the number of components of SEQ RBD
 *                      system and T is the number of time instants, ordered according
 *                      to the activation sequence
 *      output: this array contains the reliabilities of SEQ RBD system computed at
 *                      the provided time instants
 *      numComponents: number of components in SEQ RBD system (N)
 *      numTimes: number of time instants over which SEQ RBD shall be computed (T)
 *      deltaT: time difference between two consecutive time instants
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdSeq(double *reliabilities, double *output, unsigned char numComponents, unsigned int numTimes, double deltaT);

/**
 * rbdUnreliability
 *
 * Compute unreliability given the RBD reliability curve
 *
 * Input:
 *      double *reliability
 *      unsigned int numTimes
 *
 * Output:
 *      double *unreliability
 *
 * Description:
 *  This function computes the unreliability curve over time given its corresponding
 *  reliability curve
 *
 * Parameters:
 *      reliability: this array contains the input reliability curve at the provided
 *                      time instants
 *      unreliability: this array is filled with the unreliability curve at the
 *                      provided time instants
 *      numTimes: number of time instants over which unreliability curve shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdUnreliability(double *reliability, double *unreliability, unsigned int numTimes);

/**
 * rbdReliabilitySum
 *
 * Compute the sum of two reliability curves
 *
 * Input:
 *      double *r1
 *      double *r2
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the sum of the two provided reliability curves over time
 *
 * Parameters:
 *      r1: this array contains the first input reliability curve at the provided
 *                      time instants
 *      r2: this array contains the second input reliability curve at the provided
 *                      time instants
 *      output: this array is filled with the sum of the reliability curves at the
 *                      provided time instants
 *      numTimes: number of time instants over which unreliability curve shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdReliabilitySum(double *r1, double *r2, double *output, unsigned int numTimes);

/**
 * rbdReliabilityMul
 *
 * Compute the product of two reliability curves
 *
 * Input:
 *      double *r1
 *      double *r2
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function computes the pointwise product of the two provided reliability curves over time
 *
 * Parameters:
 *      r1: this array contains the first input reliability curve at the provided
 *                      time instants
 *      r2: this array contains the second input reliability curve at the provided
 *                      time instants
 *      output: this array is filled with the product of the reliability curves at the
 *                      provided time instants
 *      numTimes: number of time instants over which reliability curve shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdReliabilityMul(double *r1, double *r2, double *output, unsigned int numTimes);

/**
 * rbdReliabilityScale
 *
 * Scale a reliability curve by a constant factor
 *
 * Input:
 *      double *reliability
 *      double factor
 *      unsigned int numTimes
 *
 * Output:
 *      double *output
 *
 * Description:
 *  This function multiplies the provided reliability curve by a constant scalar factor
 *  over time, capping the output in [0.0, 1.0]
 *
 * Parameters:
 *      reliability: this array contains the input reliability curve at the provided
 *                      time instants
 *      factor: constant scaling factor
 *      output: this array is filled with the scaled reliability curve at the
 *                      provided time instants
 *      numTimes: number of time instants over which reliability curve shall be computed (T)
 *
 * Return (int):
 *  0 in case of successful computation, < 0 otherwise
 */
EXTERN int rbdReliabilityScale(double *reliability, double factor, double *output, unsigned int numTimes);


#ifdef  __cplusplus
}
#endif


#endif /* RBD_H_ */
