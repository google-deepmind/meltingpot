--[[ Copyright 2022 DeepMind Technologies Limited.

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

local function reaction(priority)
  return {
      priority = priority,
      reactants = {a = 1},
      products = {b = 1},
  }
end

function tests.invalidPrioritiesAreRejected()
  for _, priority in ipairs({1.5, 0, -1, math.huge, '2'}) do
    local algebra = components.ReactionAlgebra{
        reactions = {a = reaction(1), b = reaction(priority)},
    }
    local ok, message = pcall(function()
      algebra:getPrioritizedIndices()
    end)
    assert(not ok, 'Invalid priority must be rejected: ' .. tostring(priority))
    assert(string.find(message, 'positive integers', 1, true))
  end
end

function tests.sparsePriorityBandsRetainAndShuffleAllReactions()
  local algebra = components.ReactionAlgebra{
      reactions = {a = reaction(2), b = reaction(2), c = reaction(5)},
  }
  local indices = algebra:getPrioritizedIndices()
  assert(#indices == 3)
  local reactant = components.Reactant{
      reactivities = {},
      priorityMode = true,
      shuffleReactionCheckOrder = true,
  }
  reactant._algebra = algebra
  reactant._reactionIndices = indices
  for i = 1, 4 do
    reactant:_priorityRespectingShuffle()
    assert(#reactant._reactionIndices == 3)
    local seen = {}
    for j, index in ipairs(reactant._reactionIndices) do
      local priority = algebra:getReactionByIndex(index).priority
      assert(priority == (j <= 2 and 2 or 5))
      assert(not seen[index])
      seen[index] = true
    end
  end
end

return test_runner.run(tests)
