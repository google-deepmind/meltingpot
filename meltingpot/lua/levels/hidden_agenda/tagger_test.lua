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

local components = require 'meltingpot.lua.levels.hidden_agenda.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeTagger(mode, metrics)
  local tagger = components.Tagger{
      cooldownTime = 4, beamLength = 3, beamRadius = 0,
      removeHitPlayer = mode,
  }
  local progress = {
      getTeleportSpawnGroup = function() return 'teleportSpawnPoints' end,
      checkImpostorTagWin = function() end,
  }
  local scene = {}
  function scene:hasComponent(name)
    return name == 'GlobalMetricHolder' and metrics ~= nil
  end
  function scene:getComponent(name)
    if name == 'Progress' then return progress end
    if name == 'GlobalMetricHolder' then return metrics end
    error('Unexpected component: ' .. name)
  end
  local victim = {reward = 0, active = true}
  local avatar = {
      getIndex = function() return 1 end,
      getAliveState = function() return 'player' end,
      addReward = function(self, amount)
        victim.reward = victim.reward + amount
      end,
  }
  local role = {
      checkActive = function() return victim.active end,
      inactivatePlayer = function() victim.active = false end,
      changePlayerStatus = function() end,
  }
  function victim:getComponent(name)
    return assert(({Avatar = avatar, Role = role})[name])
  end
  function victim:teleportToGroup(group, state)
    assert(group == 'teleportSpawnPoints', 'Missing configured teleport group')
    self.teleportGroup = group
    self.teleportState = state
  end
  victim.simulation = {getSceneObject = function() return scene end}
  tagger.gameObject = victim
  return tagger, victim
end

function tests.teleportModeInitializesDestinationAndCooldown()
  local tagger = makeTagger('teleport')
  tagger:start()
  assert(tagger:getTeleportSpawnGroup() == 'teleportSpawnPoints')
  assert(tagger._coolingTimer == 5)
end

function tests.tagTeleportsVictimToConfiguredGroup()
  local tagger, victim = makeTagger('teleport')
  tagger:start()
  local hitter = {reward = 0}
  local avatar = {
      getIndex = function() return 2 end,
      addReward = function(self, amount) hitter.reward = hitter.reward + amount end,
  }
  function hitter:getComponent(name)
    assert(name == 'Avatar')
    return avatar
  end
  assert(tagger:onHit(hitter, 'tagHit'))
  assert(victim.teleportGroup == 'teleportSpawnPoints')
  assert(victim.teleportState == 'player')
  assert(victim.reward == -5 and hitter.reward == 5)
  assert(not victim.active)
end

function tests.freezeModeStillInitializesMetricsAndCooldown()
  local matrix = {}
  local tagger = makeTagger('freeze', {playerTagMatrix = matrix})
  tagger:start()
  assert(tagger.playerTagMatrix == matrix)
  assert(tagger._coolingTimer == 5)
end

return test_runner.run(tests)
