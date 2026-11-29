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

local components = require 'meltingpot.lua.levels.coop_mining.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeBeam(cooldown)
  local beam = components.MineBeam{
      cooldownTime = cooldown, beamLength = 3, beamRadius = 0,
      agentRole = 'none',
      roleRewardForMining = {}, roleRewardForExtracting = {},
  }
  local object = {hits = 0, actions = {mine = 1}}
  local avatar = {
      getVolatileData = function() return {actions = object.actions} end,
  }
  function object:getComponent(name)
    assert(name == 'Avatar')
    return avatar
  end
  function object:hitBeam(name)
    assert(name == 'mine')
    self.hits = self.hits + 1
  end
  beam.gameObject = object
  return beam, object
end

function tests.zeroCooldownAllowsMiningEveryStep()
  local beam, object = makeBeam(0)
  assert(beam:readyToShoot() == 1)
  for i = 1, 3 do
    beam:update()
    assert(object.hits == i)
    assert(beam:readyToShoot() == 1)
  end
end

function tests.negativeCooldownDisablesMining()
  local beam, object = makeBeam(-1)
  for i = 1, 3 do
    assert(beam:readyToShoot() == 0)
    beam:update()
    assert(object.hits == 0)
  end
end

function tests.positiveCooldownPreservesFiringCadence()
  local beam, object = makeBeam(3)
  assert(beam:readyToShoot() == 1)
  beam:update()
  assert(object.hits == 1)
  assert(beam:readyToShoot() == 0)
  beam:update()
  assert(object.hits == 1)
  assert(math.abs(beam:readyToShoot() - 1 / 3) < 1e-9)
  beam:update()
  assert(object.hits == 1)
  assert(math.abs(beam:readyToShoot() - 2 / 3) < 1e-9)
  beam:update()
  assert(object.hits == 2)
end

return test_runner.run(tests)
