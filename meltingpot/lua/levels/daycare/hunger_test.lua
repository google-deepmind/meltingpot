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

local function makeHunger(frames, isChild)
  local hunger = components.Hunger{framesTillHungry = frames}
  local object = {state = 'player'}
  local named = {
      Role = {isChild = function() return isChild end},
      PlayerGrasp = {_graspedObject = 'empty'},
      Avatar = {getIndex = function() return 1 end},
  }
  function object:getComponent(name) return assert(named[name]) end
  function object:getState() return self.state end
  function object:setState(state) self.state = state end
  hunger.gameObject = object
  hunger:reset()
  return hunger, object
end

function tests.invalidFrameCountsAreRejected()
  for _, frames in ipairs({0, -1, 1.5, math.huge, 0 / 0}) do
    local ok, message = pcall(function()
      components.Hunger{framesTillHungry = frames}
    end)
    assert(not ok, 'Invalid hunger duration accepted: ' .. tostring(frames))
    assert(string.find(message, 'positive integer', 1, true))
  end
end

function tests.childStarvesAfterConfiguredWholeFrames()
  local hunger, object = makeHunger(3, true)
  assert(hunger:getNeed() == 1)
  for step = 1, 2 do
    hunger:update()
    assert(object.state == 'player')
    assert(hunger:getNeed() == (3 - step) / 3)
  end
  hunger:update()
  assert(object.state == 'playerWait')
  assert(hunger:getNeed() == 0)
  hunger:update()
  assert(hunger:getNeed() == 0)
end

function tests.parentDoesNotStarve()
  local hunger, object = makeHunger(1, false)
  for _ = 1, 3 do
    hunger:update()
    assert(object.state == 'player')
    assert(hunger:getNeed() == 1)
  end
end

return test_runner.run(tests)
