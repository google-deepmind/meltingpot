--[[ Copyright 2026 DeepMind Technologies Limited.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
]]

local components = require 'meltingpot.lua.levels.daycare.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function weights()
  return {empty = 0, appleTree = 2, bananaTree = 0,
          appleShrub = 0, bananaShrub = 6}
end

function tests.zeroTotalIsRejectedAtConstruction()
  local probabilities = weights()
  probabilities.appleTree = 0
  probabilities.bananaShrub = 0
  local ok = pcall(function()
    components.TreeType{probabilities = probabilities}
  end)
  assert(not ok, 'All-zero probabilities must be rejected')
end

function tests.negativeAndNonfiniteWeightsAreRejected()
  for _, weight in ipairs({-1, math.huge, 0 / 0, 'invalid'}) do
    local probabilities = weights()
    probabilities.appleTree = weight
    local ok = pcall(function()
      components.TreeType{probabilities = probabilities}
    end)
    assert(not ok, 'Invalid tree weight must be rejected')
  end
end

function tests.overflowingTotalIsRejected()
  local probabilities = weights()
  probabilities.appleTree = 1e308
  probabilities.bananaShrub = 1e308
  local ok = pcall(function()
    components.TreeType{probabilities = probabilities}
  end)
  assert(not ok, 'Non-finite total must be rejected')
end

function tests.normalizationPreservesWeightsAndCallerConfiguration()
  local probabilities = weights()
  local tree = components.TreeType{probabilities = probabilities}
  assert(tree._config.probabilities.appleTree == 0.25)
  assert(tree._config.probabilities.bananaShrub == 0.75)
  assert(tree._config.probabilities.empty == 0)
  assert(probabilities.appleTree == 2 and probabilities.bananaShrub == 6,
         'Normalization changed the caller configuration')
end

function tests.singlePositiveWeightStillSpawnsItsTree()
  local probabilities = weights()
  probabilities.appleTree = 0
  local tree = components.TreeType{probabilities = probabilities}
  local object = {}
  function object:setState(state) self.state = state end
  tree.gameObject = object
  tree:spawn()
  assert(object.state == 'bananaShrub')
end

return test_runner.run(tests)
