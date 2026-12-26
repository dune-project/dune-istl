// SPDX-FileCopyrightText: Copyright © DUNE Project contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-DUNE-exception
// -*- tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 2 -*-
// vi: set et ts=4 sw=2 sts=2:
#include <algorithm>
#include <memory>

#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>

#include <dune/istl/bcrsmatrix.hh>
#include <dune/istl/bvector.hh>
#include <dune/istl/operators.hh>
#include <dune/istl/preconditioners.hh>
#include <dune/istl/paamg/amg.hh>
#include <dune/istl/test/laplacian.hh>

using namespace Dune;

// An AMG configured by a parameter tree equals an AMG configured by a criterion with the same parameters
int main()
{
  using Matrix = BCRSMatrix<double>;
  using Vector = BlockVector<double>;
  using Operator = MatrixAdapter<Matrix, Vector, Vector>;
  using Smoother = SeqSSOR<Matrix, Vector, Vector>;
  using AMG = Amg::AMG<Operator, Vector, Smoother>;
  using Criterion = Amg::CoarsenCriterion<Amg::SymmetricCriterion<Matrix, Amg::Diagonal<0>>>;

  Matrix A;
  setupLaplacian(A, 64);
  const auto op = std::make_shared<const Operator>(A);

  ParameterTree configuration;
  configuration["coarsenTarget"] = "100";
  configuration["minCoarseningRate"] = "1.5";
  configuration["accumulationMode"] = "successive";
  configuration["defaultAggregationSizeMode"] = "isotropic";
  configuration["defaultAggregationDimension"] = "2";
  configuration["maxAggregateDistance"] = "3";
  AMG amgFromConfiguration(op, configuration);

  Criterion criterion;
  criterion.setCoarsenTarget(100);
  criterion.setMinCoarsenRate(1.5);
  criterion.setAccumulate(Amg::AccumulationMode::successiveAccu);
  criterion.setDefaultValuesIsotropic(2, 3);
  criterion.setMaxDistance(3);
  AMG amg(*op, criterion);

  Vector x(A.N()), y(A.N()), d(A.N());
  x = 0.0;
  y = 0.0;
  d = 1.0;
  amg.pre(x, d);
  amg.apply(x, d);
  amgFromConfiguration.pre(y, d);
  amgFromConfiguration.apply(y, d);

  TestSuite t;
  t.check(amgFromConfiguration.levels() == amg.levels()) << "different number of levels";
  t.check(std::equal(x.begin(), x.end(), y.begin())) << "different preconditioner application";
  return t.exit();
}
