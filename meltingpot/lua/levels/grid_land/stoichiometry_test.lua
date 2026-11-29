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

local components = require 'meltingpot.lua.levels.grid_land.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeReaction(reactants, products)
  return components.ReactionAlgebra{
      reactions = {
          test = {reactants = reactants, products = products},
      },
  }
end

function tests.fractionalCountsCannotPassConservationCheck()
  for _, reaction in ipairs({
      {{a = 1.5, b = 0.5}, {c = 2}},
      {{a = 2}, {b = 1.5, c = 0.5}},
  }) do
    local ok, message = pcall(makeReaction, reaction[1], reaction[2])
    assert(not ok, 'Fractional molecule counts must be rejected')
    assert(string.find(message, 'nonnegative integer', 1, true))
  end
end

function tests.negativeCountsCannotPassConservationCheck()
  for _, reaction in ipairs({
      {{a = 2, b = -1}, {c = 1}},
      {{a = 1}, {b = 2, c = -1}},
  }) do
    local ok, message = pcall(makeReaction, reaction[1], reaction[2])
    assert(not ok, 'Negative molecule counts must be rejected')
    assert(string.find(message, 'nonnegative integer', 1, true))
  end
end

function tests.validIntegerCountsExpandToBalancedLists()
  local algebra = makeReaction({a = 2, b = 1, unused = 0},
                               {c = 1, d = 2})
  local reaction = algebra:getReactionByIndex(1)
  assert(#reaction.reactants.list == 3)
  assert(#reaction.products.list == 3)
  assert(reaction.reactants.stateToNumRequired.a == 2)
  assert(reaction.products.stateToNumToProduce.d == 2)
end

function tests.unbalancedIntegerCountsRemainRejected()
  assert(not pcall(makeReaction, {a = 2}, {b = 1}))
end

return test_runner.run(tests)
