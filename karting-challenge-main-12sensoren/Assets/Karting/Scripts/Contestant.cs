using System;
using System.Collections.Generic;
using KartGame.Track;
using UnityEngine;
using UnityEngine.Events;
using System.Collections;


public class Contestant : Objective {

  public bool showLapTime = true;

  private int Laps = 0;
  private float? bestLapTime = null; 
  
  private List<string> checkpoints = new List<string>();
  private float lapStart = 0;

  IEnumerator Start(){
    title = transform.name;
    TimeManager.OnSetTime(totalTimeInSecs, isTimed, gameMode);
    yield return new WaitForEndOfFrame();
    Register();
  }

  public override void UpdateTournament(TargetObject target, GameObject agent, bool finishLap){
    if(agent.name != transform.name) return;
    if (finishLap) {
      if (lapComplete()) {
        float lap = resetLap(); Laps++;
        if(showLapTime) if(bestLapTime == null | lap < bestLapTime) bestLapTime = lap;
      }
      if(showLapTime) lapStart = Time.time;
    } 

    if (!checkpoints.Contains(target.name)) checkpoints.Add(target.name);  
    UpdateHUD();

  }

  void Update() { if (!showLapTime | lapStart == 0) return; UpdateHUD(); }

  void UpdateHUD() {
    string title = $"{transform.name}"; if(showLapTime) title+=$"   \t\t\t{stringTime(Time.time - lapStart)}";
    string description = $"{Laps} Laps "; if(bestLapTime!=null) description += $"\t(Best: {stringTime((float)(bestLapTime))})";
    string counter = $"{checkpoints.Count} / {NumberOfPickupsTotal} Checkpoints";
    onUpdateObjective?.Invoke(new UnityActionUpdateObjective(this, title, description, counter, false, String.Empty));
  }

  private bool lapComplete(){
    return checkpoints.Count >= NumberOfPickupsTotal;
  }

  private float resetLap(){
    checkpoints = new List<string>();
    return (Time.time - lapStart);
  }

  private string stringTime(float lapTime) {
    int intTime = (int)(lapTime);
    float fraction = (lapTime * 100) % 100; if (fraction > 99) fraction = 99;
    return string.Format("{0}:{1:00}:{2:00}", intTime / 60, intTime % 60, fraction);
  }

  protected override void ReachCheckpoint(int remaining){}
}
