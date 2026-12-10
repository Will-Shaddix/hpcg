// One region of interest (ROI) per run.
//
// Every Compute* kernel is called many times: the reference timing,
// CG_ref, TestCG (on a matrix whose diagonal is scaled by 1e6, first
// without preconditioning), the optimization CG and the timed CG sets.
// A marker placed unconditionally in a kernel would therefore emit many
// roi_begin_/roi_end_ pairs, the first of them in TestCG.
//
// Instead, main() arms the ROI right before the first timed CG call, and
// the kernel selected with KERNEL_* marks only its first call after that:
// on the real matrix, inside a preconditioned CG call. The begin disarms,
// so nested or later calls of the kernel do not mark again.
//
// Warm-up (HPCG_ROI_WARM=W, read by main() when it arms the ROI; default 0).
// A checkpoint taken at the begin restores with empty caches (takes run
// without a cache hierarchy), so with W = 0 the measured call runs on a cold
// hierarchy. With W > 0 the begin (and so the checkpoint) stays where it is,
// but that call and the next W - 1 calls of the kernel on the finest-level
// matrix run as warm-up; before the following call every rank enters a
// barrier and rank 0 resets the stats (roi_measure_begin_), and that call is
// the one measured and ended with roi_end_. Calls on coarser MG levels are
// not counted. W = 0 is exactly the behaviour without warm-up.
#ifndef HPCG_ROI_HPP
#define HPCG_ROI_HPP

#ifdef ANNOTATE
extern "C" {
#include <annotate.h>
}
#ifndef HPCG_NO_MPI
#include <mpi.h>
#endif

// Set by main() before the first timed CG call (defined in main.cpp).
extern bool hpcg_roi_armed;
// Warm-up calls after the begin (HPCG_ROI_WARM), set by main() when arming.
extern int hpcg_roi_warm;
// The finest-level matrix (the one CG is called with), set by main().
extern const void * hpcg_roi_level;
// This process's rank, set by main().
extern int hpcg_roi_rank;
// Warm-up calls still to run after the begin; -1 when not warming up.
extern int hpcg_roi_warm_left;

// Called at the start of every call of the KERNEL_* kernel, with the matrix
// it runs on (nullptr for kernels without one; those count every call).
// Marks the ROI's begin if it is armed, and disarms it. Returns whether the
// call is the measured one, to be passed to HpcgRoiEnd.
inline bool HpcgRoiBegin(const void * level = nullptr) {
  if (hpcg_roi_armed) {
    hpcg_roi_armed = false;
    roi_begin_();
#ifdef SYNC_ON_ROI
    annotate_synchronize_(1);
#endif
    if (hpcg_roi_warm <= 0) return true;
    // This call is the first warm-up call.
    hpcg_roi_warm_left = hpcg_roi_warm - 1;
    return false;
  }
  if (hpcg_roi_warm_left < 0) return false;
  if (level != nullptr && level != hpcg_roi_level) return false;
  if (hpcg_roi_warm_left > 0) {
    --hpcg_roi_warm_left;
    return false;
  }
  // Warm-up done: this call is measured.
  hpcg_roi_warm_left = -1;
#ifndef HPCG_NO_MPI
  MPI_Barrier(MPI_COMM_WORLD);
#endif
  if (hpcg_roi_rank == 0) roi_measure_begin_();
  return true;
}

// Marks the ROI's end if HpcgRoiBegin returned true for this call.
inline void HpcgRoiEnd(bool began) {
  if (!began) return;
  roi_end_();
#ifdef SYNC_ON_ROI
  annotate_synchronize_(2);
#endif
}
#endif // ANNOTATE

#endif // HPCG_ROI_HPP
