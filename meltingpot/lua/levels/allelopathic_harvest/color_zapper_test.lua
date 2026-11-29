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

local components = require 'meltingpot.lua.levels.allelopathic_harvest.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeZapper(cooldown)
  local zapper = components.ColorZapper{
      cooldownTime = cooldown, beamLength = 3, beamRadius = 0,
      numColorZappers = 3, beamColors = {{255, 0, 0}, {0, 255, 0},
                                        {0, 0, 255}},
  }
  local actions = {fire_1 = 0, fire_2 = 0, fire_3 = 0}
  local avatar = {getVolatileData = function() return {actions = actions} end}
  local object = {hits = {}}
  function object:getComponent(name)
    if name == 'Avatar' then return avatar end
    if name == 'Zapper' then return {} end
    error('Unexpected component: ' .. name)
  end
  object.simulation = {
      getSceneObject = function()
        return {getComponent = function() return {} end}
      end,
  }
  function object:hitBeam(name, length, radius)
    table.insert(self.hits, name)
  end
  zapper.gameObject = object
  zapper:reset()
  local updaters = {}
  zapper:registerUpdaters{
      registerUpdater = function(self, config)
        table.insert(updaters, config.updateFn)
      end,
  }
  local function frame(color)
    for i = 1, 3 do actions['fire_' .. i] = (i == color) and 1 or 0 end
    zapper:preUpdate()
    for _, update in ipairs(updaters) do update() end
    return #object.hits
  end
  return zapper, object, frame
end

function tests.cooldownCountsFullFramesForEveryColor()
  for color = 1, 3 do
    local zapper, object, frame = makeZapper(2)
    assert(frame(color) == 1)
    assert(zapper._coolingTimer == 2, 'Firing frame consumed cooldown')
    assert(frame(color) == 1)
    assert(zapper._coolingTimer == 1)
    assert(frame(color) == 1, 'Beam fired during the last cooldown frame')
    assert(zapper._coolingTimer == 0)
    assert(frame(color) == 2)
    assert(object.hits[2] == 'fire_' .. color)
  end
end

function tests.changingColorDoesNotBypassCooldown()
  local _, object, frame = makeZapper(1)
  assert(frame(1) == 1)
  assert(frame(3) == 1)
  assert(frame(2) == 2)
  assert(object.hits[2] == 'fire_2')
end

function tests.zeroCooldownAndDisabledBeams()
  local _, _, ready = makeZapper(0)
  assert(ready(1) == 1)
  assert(ready(2) == 2)
  assert(ready(3) == 3)
  local _, _, disabled = makeZapper(-1)
  assert(disabled(1) == 0)
  assert(disabled(2) == 0)
end

return test_runner.run(tests)
