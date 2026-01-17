using UnityEngine;
using System.Collections;

/// <summary>
/// This class inherits from TargetObject and represents a TorunamentObject for Multi-Agent racing challenges.
/// </summary>
public class TournamentObject : TargetObject
{

    void Start() { Register(); }

    void OnTriggerEnter(Collider other)
    {
        if (!((layerMask.value & 1 << other.gameObject.layer) > 0 && other.CompareTag("Player"))) return;

        if (CollectSound)
        {
            AudioUtility.CreateSFX(CollectSound, transform.position, AudioUtility.AudioGroups.Pickup, 0f);
        }

        if (spawnPrefabOnPickup)
        {
            var vfx = Instantiate(spawnPrefabOnPickup, CollectVFXSpawnPoint.position, Quaternion.identity);
            Destroy(vfx, destroySpawnPrefabDelay);
        }

        Objective.OnUpdateTournament?.Invoke(this, other.transform.parent.gameObject, finishLap);

        if (respawnAfter > 0f)
        {
            gameObject.GetComponent<Renderer>().enabled = false;
            Waiter.Wait(1, () => gameObject.GetComponent<Renderer>().enabled = true);
        }

        if (resetColorAfter > 0f)
        {
            Color defaultColor = new Color(0f, 0f, 0f, 1f);
            // get color of kart that reached this checkpoint
            Color triggeredColor = other.gameObject.transform.root.Find("KartVisual/Kart/Kart_Body").GetComponent<Renderer>().material.color;

            // get renderer of this checkpoint
            var renderer = gameObject.GetComponent<Renderer>();

            // change emission color of this checkpoint ("glows" in the color of the kart that entered it)
            GetComponent<Renderer>().material.SetColor("_EmissionColor", triggeredColor);
            GetComponent<Renderer>().material.EnableKeyword("_EMISSION");

            Waiter.Wait(resetColorAfter, () => GetComponent<Renderer>().material.SetColor("_EmissionColor", defaultColor));
        }
    }

}


public class Waiter : MonoBehaviour
{
    static Waiter instance = null;
    static Waiter Instance
    {
        get
        {
            if (instance == null) instance = new GameObject("Waiter").AddComponent<Waiter>();
            return instance;
        }
    }
    private void Awake() { instance = this; }
    private void OnDestroy() { if (instance == this) instance = null; }

    IEnumerator WaitRoutine(float duration, System.Action callback)
    {
        yield return new WaitForSeconds(duration); callback?.Invoke();
    }

    public static void Wait(float seconds, System.Action callback)
    {
        Instance.StartCoroutine(Instance.WaitRoutine(seconds, callback));
    }
}