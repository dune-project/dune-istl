// SPDX-FileCopyrightText: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception
// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:

/** \file
 * \brief MatrixHierarchy releases all memory if the coarsening stops early or throws an exception.
 */

#include "config.h"

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <new>
#include <string>

#include <dune/common/exceptions.hh>
#include <dune/common/fmatrix.hh>
#include <dune/common/fvector.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/shared_ptr.hh>
#include <dune/common/test/testsuite.hh>

#include <dune/istl/bcrsmatrix.hh>
#include <dune/istl/bvector.hh>
#include <dune/istl/operators.hh>
#include <dune/istl/paamg/aggregates.hh>
#include <dune/istl/paamg/matrixhierarchy.hh>
#include <dune/istl/paamg/pinfo.hh>

#include "anisotropic.hh"

// Count the memory blocks in use, to find leaks also without a sanitizer.
// It is volatile because compilers may assume that a call to operator new does not change our
// variables. Clang then keeps an old count across the call and loses an increment.
static volatile std::ptrdiff_t usedBlocks = 0;

void* operator new(std::size_t size)
{
  void* p = std::malloc(size > 0 ? size : 1);
  if (not p)
    throw std::bad_alloc();
  usedBlocks = usedBlocks + 1; // ++ on volatile is deprecated in C++20
  return p;
}

void operator delete(void* p) noexcept
{
  if (p)
    usedBlocks = usedBlocks - 1;
  std::free(p);
}

void operator delete(void* p, std::size_t) noexcept
{
  operator delete(p);
}

using Mat = Dune::BCRSMatrix<Dune::FieldMatrix<double,1,1>>;
using Vector = Dune::BlockVector<Dune::FieldVector<double,1>>;
using BaseCriterion = Dune::Amg::CoarsenCriterion<Dune::Amg::SymmetricCriterion<Mat,Dune::Amg::FirstDiagonal>>;

//! Criterion that stops the coarsening on a chosen level, regularly or with an exception.
struct TestCriterion : public BaseCriterion
{
  enum class Stop { never, rate, exception };

  TestCriterion(int coarsenTarget, Stop stop, int stopLevel)
    : BaseCriterion(15, coarsenTarget), stop_(stop), stopLevel_(stopLevel)
  {
    setDebugLevel(0);
  }

  // Asked once per level, after the aggregates have been built.
  double minCoarsenRate() const
  {
    if (stop_ == Stop::never or level_++ < stopLevel_)
      return 1.0;
    if (stop_ == Stop::exception)
      DUNE_THROW(Dune::MathError, "Exception while coarsening");
    return 1e10;
  }

private:
  Stop stop_;
  int stopLevel_;
  mutable int level_ = 0;
};

using Stop = TestCriterion::Stop;

//! Build a hierarchy, delete it and compare the number of memory blocks.
template<class Overlap, class Operator, class Communication>
Dune::TestSuite testRelease(std::shared_ptr<Operator> op, std::shared_ptr<Communication> comm,
                            TestCriterion criterion, Stop stop, std::size_t levels, const std::string& name)
{
  Dune::TestSuite t(name);
  bool thrown = false;
  auto build = [&] {
    using Hierarchy = Dune::Amg::MatrixHierarchy<Operator,Communication>;
    TestCriterion c = criterion;
    Hierarchy hierarchy(op, comm);
    try {
      hierarchy.template build<Dune::NegateSet<Overlap>>(c);
      if (stop == Stop::rate)
        t.check(hierarchy.levels() == levels) << "Expected " << levels << " levels, got " << hierarchy.levels();
      else
        t.check(hierarchy.levels() > 2) << "The test needs several levels";
    }
    catch (const Dune::MathError&) {
      thrown = true;
    }
  };

  build(); // things that are allocated only once, such as buffers of streams, do not count
  const std::ptrdiff_t before = usedBlocks;
  build();
  const std::ptrdiff_t leaked = usedBlocks - before;
  t.check(leaked == 0) << leaked << " memory blocks are not released";
  t.check(thrown == (stop == Stop::exception)) << "Exception " << (thrown ? "not expected" : "missing");
  return t;
}

Dune::TestSuite testSequential()
{
  Dune::TestSuite t("sequential");
  using Operator = Dune::MatrixAdapter<Mat,Vector,Vector>;
  using Communication = Dune::Amg::SequentialInformation;

  Dune::ParallelIndexSet<int,LocalIndex,512> indices;
  int n;
  auto matrix = std::make_shared<Mat>(
    setupAnisotropic2d<Mat::block_type>(30, indices, Dune::Communication<Dune::No_Comm>(), &n, 1));
  auto op = std::make_shared<Operator>(matrix);
  auto comm = std::make_shared<Communication>();

  auto test = [&](Stop stop, int level, const std::string& name) {
    t.subTest(testRelease<Communication::OwnerSet>(op, comm, TestCriterion(10, stop, level), stop, level+1, name));
  };
  test(Stop::never, 0, "not stopped");
  for (int level : {0, 1}) {
    test(Stop::rate, level, "rate too small on level " + std::to_string(level));
    test(Stop::exception, level, "exception on level " + std::to_string(level));
  }
  return t;
}

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  return testSequential().exit();
}
