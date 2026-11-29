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

local function makeCell(state)
  local reactant = components.Reactant{reactivities = {}}
  local product = components.Product{}
  local object = {state = state}
  function object:getState() return self.state end
  function object:setState(state) self.pendingState = state end
  function object:getComponent(name)
    return assert(({Reactant = reactant, Product = product})[name])
  end
  reactant.gameObject = object
  product.gameObject = object
  reactant:reset()
  product:reset()
  reactant._reactants = {stateToNumRequired = {a = 1, b = 1}}
  return object, reactant, product
end

function tests.blockedInitiatorCannotTriggerNeighborReaction()
  local source, reactant = makeCell('a')
  local a = makeCell('a')
  local b = makeCell('b')
  reactant:block()
  local possible = reactant:_trySpecificReaction({source, a, b})
  assert(not possible, 'Blocked initiator must not trigger a reaction')
end

function tests.activatingInitiatorCannotTriggerNeighborReaction()
  local source, reactant, product = makeCell('a')
  local a = makeCell('a')
  local b = makeCell('b')
  product:activate('b', 'other', 'a')
  local possible = reactant:_trySpecificReaction({source, a, b})
  assert(not possible)
end

function tests.absentInitiatorCannotTriggerNeighborReaction()
  local _, reactant = makeCell('a')
  local a = makeCell('a')
  local b = makeCell('b')
  local possible = reactant:_trySpecificReaction({a, b})
  assert(not possible)
end

function tests.initiatorIsAmongSelectedReactants()
  local source, reactant = makeCell('a')
  local a = makeCell('a')
  local b = makeCell('b')
  local possible, nearby = reactant:_trySpecificReaction({a, b, source})
  assert(possible)
  assert(nearby.a[1] == source, 'Initiator must be selected')
  assert(nearby.b[1] == b)
end

function tests.existingSelectionOrderAndInsufficientReactants()
  local source, reactant = makeCell('a')
  local a = makeCell('a')
  local b = makeCell('b')
  reactant._reactants.stateToNumRequired.a = 2
  local possible, nearby = reactant:_trySpecificReaction({a, source, b})
  assert(possible)
  assert(nearby.a[1] == a and nearby.a[2] == source)
  assert(not reactant:_trySpecificReaction({source, b}))
end

return test_runner.run(tests)
