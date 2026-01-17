﻿using UnityEngine;

public abstract class TargetObject : MonoBehaviour
{
  [Header("Target Object")]
  
  [Tooltip("Layers to trigger with")]
  public LayerMask layerMask;

  [Tooltip("Respawn after this time. Set to zero for no destruction")]
  public float respawnAfter = 0f;

  [Tooltip("Set default (no) emission color after this time. Set to zero for no color change.")]
  public float resetColorAfter = 1f;

  [Tooltip("Is this the first/last lap object?")]
  public bool finishLap;

  [Header("VFX")]

  [Tooltip("New Gameobject (a VFX for example) to spawn when you trigger this PickupObject")]
  public GameObject spawnPrefabOnPickup;

  [Tooltip("The point at which the collect VFX is spawned")]
  public Transform CollectVFXSpawnPoint;

  [Tooltip("Destroy the spawned spawnPrefabOnPickup gameobject after this delay time. Time is in seconds.")]
  public float destroySpawnPrefabDelay = 10;

  [Tooltip("Sound played when receiving damages")]
  public AudioClip CollectSound;

  [HideInInspector]
  public bool active;

  [Tooltip("Which game mode are you playing?")]
  public GameMode gameMode;

  protected void Register() {
      Objective.OnRegisterPickup?.Invoke(this);
  }
}
