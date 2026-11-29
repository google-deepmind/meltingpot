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

local function makeVesicle()
  local vesicle = components.AvatarVesicle{
      playerIndex = 1,
      preInitState = 'preInit',
      initialState = 'empty',
      waitState = 'wait',
  }
  local product = components.Product{}
  local object = {state = 'empty'}
  function object:getState() return self.state end
  function object:setState(state) self.pendingState = state end
  function object:getComponent(name)
    assert(name == 'Product')
    return product
  end
  vesicle.gameObject = object
  product.gameObject = object
  vesicle:reset()
  product:reset()
  return vesicle, product
end

function tests.explicitBlockAndProductActivationBothPreventIO()
  local vesicle, product = makeVesicle()
  assert(not vesicle:isBlocked())
  vesicle:block()
  assert(vesicle:isBlocked(), 'An explicitly blocked vesicle must not swap')
  vesicle:reset()
  assert(not vesicle:isBlocked())
  product:activate('compound', 'reaction', 'empty')
  assert(vesicle:isBlocked(), 'An activating vesicle must not swap')
  vesicle:block()
  assert(vesicle:isBlocked(), 'Both blocks must keep the vesicle unavailable')
end

local function makeCell(state)
  local cell = components.Cell{
      numCellStates = 3,
      statesToProperties = {},
      radius = 1,
      interactionLayers = {'lowerPhysical'},
  }
  local product = components.Product{}
  local reactant = components.Reactant{reactivities = {}}
  local object = {state = state}
  function object:getState() return self.state end
  function object:setState(state) self.pendingState = state end
  function object:getGroups() return {} end
  local transform = {framesOld = function() return 3 end}
  function object:getComponent(name)
    return assert(({Product = product, Reactant = reactant,
                    Transform = transform})[name])
  end
  cell.gameObject = object
  product.gameObject = object
  product:reset()
  reactant:reset()
  return cell
end

function tests.secondIOCallbackCannotOverwriteReservedVesicle()
  local vesicle = makeVesicle()
  local first = makeCell('a')
  local second = makeCell('b')
  local vesicleObject = {
      getComponent = function() return vesicle end,
  }
  local hitter = {
      getComponent = function()
        return {getVesicleObject = function() return vesicleObject end}
      end,
  }
  first:onHit(hitter, 'ioHit')
  assert(vesicle.gameObject.pendingState == 'a')
  assert(first.gameObject.pendingState == 'empty')
  -- Simulate another callback before queued engine state changes take effect.
  second:onHit(hitter, 'ioHit')
  assert(vesicle.gameObject.pendingState == 'a')
  assert(second.gameObject.pendingState == nil)
end

return test_runner.run(tests)
