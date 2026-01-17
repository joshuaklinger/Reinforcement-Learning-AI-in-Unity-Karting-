using System;
using KartGame.KartSystems;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.SideChannels;
using UnityEngine;
using Random = UnityEngine.Random;

namespace KartGame.AI
{
    /// <summary>
    /// Sensors hold information such as the position of rotation of the origin of the raycast and its hit threshold
    /// to consider a "crash".
    /// </summary>
    [System.Serializable]
    public struct Sensor
    {
        public Transform Transform;
        public float RayDistance;
        public float HitValidationDistance;
    }

    /// <summary>
    /// We only want certain behaviours when the agent runs.
    /// Training would allow certain functions such as OnAgentReset() be called and execute, while Inferencing will
    /// assume that the agent will continuously run and not reset.
    /// </summary>
    public enum AgentMode
    {
        Training,
        Inferencing
    }

    /// <summary>
    /// The KartAgent will drive the inputs for the KartController.
    /// </summary>
    public class KartAgent : Agent, IInput
    {
        #region Training Modes
        [Tooltip("Are we training the agent or is the agent production ready?")]
        public AgentMode Mode = AgentMode.Training;
        [Tooltip("What is the initial checkpoint the agent will go to? This value is only for inferencing.")]
        public ushort InitCheckpointIndex;
        #endregion

        #region Senses
        [Header("Observation Params")]
        [Tooltip("What objects should the raycasts hit and detect?")]
        public LayerMask Mask;
        [Tooltip("Sensors contain ray information to sense out the world, you can have as many sensors as you need.")]
        public Sensor[] Sensors;
        [Header("Checkpoints"), Tooltip("What are the series of checkpoints for the agent to seek and pass through?")]
        public Collider[] Colliders;
        [Tooltip("What layer are the checkpoints on? This should be an exclusive layer for the agent to use.")]
        public LayerMask CheckpointMask;

        [Space]
        [Tooltip("Would the agent need a custom transform to be able to raycast and hit the track? " +
            "If not assigned, then the root transform will be used.")]
        public Transform AgentSensorTransform;
        #endregion

        #region Actions
        [Header("Action space")]
        [Tooltip("Should the agent use continuous actions")]
        public bool ContinuousActions;
        #endregion

        #region Rewards
        [Header("Rewards"), Tooltip("What penatly is given when the agent crashes?")]
        public float HitPenalty = -1f;
        [Tooltip("How much reward is given when the agent successfully passes the checkpoints?")]
        public float PassCheckpointReward;
        [Tooltip("Should typically be a small value, but we reward the agent for moving in the right direction.")]
        public float TowardsCheckpointReward;
        [Tooltip("Typically if the agent moves faster, we want to reward it for finishing the track quickly.")]
        public float SpeedReward;
        [Tooltip("Reward the agent when it keeps accelerating")]
        public float AccelerationReward;
        #endregion

        #region ResetParams
        [Header("Inference Reset Params")]
        public bool ResetWhenTouchingGround;
        #endregion

        #region TrainingEpisodeRestParams
        [Header("Training Reset Params")]
        [Tooltip("Seconds until to reset of the consecutive hit counter.")]
        public float timeToResetHitCounter = 1.0f;
        [Tooltip("This many consecutive hits end the episode.")]
        public int hitThreshold = 100;
        #endregion

        #region Debugging
        [Header("Debug Option")] [Tooltip("Should we visualize the rays that the agent draws?")]
        public bool ShowRaycasts;
        #endregion

        ArcadeKart m_Kart;
        float m_Acceleration;
        float m_Brake;
        float m_Steering;
        int m_CheckpointIndex;

        bool m_EndEpisode;
        float m_LastAccumulatedReward;

        private int consecutive_hits;
        private float timeStampOfLastHit;

        private GlobalPositionSideChannel positionSideChannel;
        private CheckpointIndexSideChannel checkpointIndexSideChannel;
        private HitObjectSideChannel hitObjectSideChannel;


        void Awake()
        {
            m_Kart = GetComponent<ArcadeKart>();
            if (AgentSensorTransform == null) AgentSensorTransform = transform;
        }

        void Start()
        {
            // If the agent is training, then at the start of the simulation, pick a random checkpoint to train the agent.
            OnEpisodeBegin();

            if (Mode == AgentMode.Inferencing) m_CheckpointIndex = InitCheckpointIndex;

             // Initialize the side channel
            positionSideChannel = new GlobalPositionSideChannel();
            SideChannelManager.RegisterSideChannel(positionSideChannel);

            checkpointIndexSideChannel = new CheckpointIndexSideChannel();
            SideChannelManager.RegisterSideChannel(checkpointIndexSideChannel);

            hitObjectSideChannel = new HitObjectSideChannel();
            SideChannelManager.RegisterSideChannel(hitObjectSideChannel);

        
        }

        void OnDestroy()
        {
            // Unregister the side channel when the agent is destroyed
            SideChannelManager.UnregisterSideChannel(positionSideChannel);
            SideChannelManager.UnregisterSideChannel(checkpointIndexSideChannel);
            SideChannelManager.UnregisterSideChannel(hitObjectSideChannel);
        }

        private bool OnGround()
        {
            return transform.position.y < 0.1;
        }

        private int GetObstacleHits()
        {
            var obstacleHits = 0;
            for (var i = 0; i < Sensors.Length; i++)
            {
                var current = Sensors[i];
                var xform = current.Transform;
                var hit = Physics.Raycast(AgentSensorTransform.position, xform.forward, out var hitInfo,
                    current.RayDistance, Mask, QueryTriggerInteraction.Ignore);
                if (hit && hitInfo.distance < current.HitValidationDistance)
                {
                    obstacleHits += 1;
                    hitObjectSideChannel.SendHitAction(2);
                }
                else if (hit){
                    hitObjectSideChannel.SendHitAction(1);
                
                }else{
                     hitObjectSideChannel.SendHitAction(0);
                }
            }
            return obstacleHits;
         }

        void FixedUpdate()
        {
            // Send the global position of the kart
            Vector3 globalPosition = transform.position;
            positionSideChannel.SendGlobalPosition(globalPosition);
            int temp = GetObstacleHits();

            switch (Mode)
            {
                case AgentMode.Training:
                    // if the agent launches itself out of the track...
                    if (OnGround())  
                    {
                        // ... end the episode
                        AddReward(HitPenalty);
                        m_EndEpisode = true;
                    }

                    // reset consecutive hit counter
                    if (consecutive_hits > 0)
                    {
                        if(Time.time - timeStampOfLastHit > timeToResetHitCounter)
                        {
                            consecutive_hits = 0;
                        }
                    }

                    // check for current hits via raycast
                    int obstacleHits = GetObstacleHits();
                    if(obstacleHits > 0)
                    {
                        timeStampOfLastHit = Time.time;
                        AddReward(obstacleHits * HitPenalty);
                        consecutive_hits += 1;
                        if (consecutive_hits > hitThreshold)
                        {
                            m_EndEpisode = true;
                        }
                    }

                    if (m_EndEpisode)
                    {
                        m_EndEpisode = false;
                        EndEpisode();
                    }

                    break;

                case AgentMode.Inferencing:
                    // if the agent launches itself out of the track...
                    if (ResetWhenTouchingGround && OnGround())
                    {
                        // ... reset it back to its last checkpoint
                        var checkpoint = Colliders[m_CheckpointIndex].transform;
                        transform.localRotation = checkpoint.rotation;
                        transform.position = checkpoint.position;
                        m_Kart.Rigidbody.velocity = default;
                        m_Steering = 0f;
                        m_Acceleration = 0f; 
                        m_Brake = 0f;
                    }
                    break;

                default:
                    break;
            }
        }

        void OnTriggerEnter(Collider other)
        {
            var maskedValue = 1 << other.gameObject.layer;
            var triggered = maskedValue & CheckpointMask;
            // Ensure that the agent touched the checkpoint and the new index is greater than the m_CheckpointIndex.
            if (triggered > 0)
            {
                FindCheckpointIndex(other, out var index);
                checkpointIndexSideChannel.SendCheckpointIndex(index);
                if (index > m_CheckpointIndex || index == 0 && m_CheckpointIndex == Colliders.Length - 1)
                {
                    AddReward(PassCheckpointReward);
                    m_CheckpointIndex = index;
                }
            }
        }

        void FindCheckpointIndex(Collider checkPoint, out int index)
        {
            for (int i = 0; i < Colliders.Length; i++)
            {
                if (Colliders[i].GetInstanceID() == checkPoint.GetInstanceID())
                {
                    index = i;
                    return;
                }
            }
            index = -1;
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            sensor.AddObservation(m_Kart.LocalSpeed());

            // Add an observation for direction of the agent to the next checkpoint.
            var next = (m_CheckpointIndex + 1) % Colliders.Length;
            var nextCollider = Colliders[next];
            if (nextCollider == null)
                return;

            var direction = (nextCollider.transform.position - m_Kart.transform.position).normalized;
            sensor.AddObservation(Vector3.Dot(m_Kart.Rigidbody.velocity.normalized, direction));

            if (ShowRaycasts)
                Debug.DrawLine(AgentSensorTransform.position, nextCollider.transform.position, Color.magenta);

            for (var i = 0; i < Sensors.Length; i++)
            {
                var current = Sensors[i];
                var xform = current.Transform;
                var hit = Physics.Raycast(AgentSensorTransform.position, xform.forward, out var hitInfo,
                    current.RayDistance, Mask, QueryTriggerInteraction.Ignore);

                if (ShowRaycasts)
                {
                    Debug.DrawRay(AgentSensorTransform.position, xform.forward * current.RayDistance, Color.green);
                    Debug.DrawRay(AgentSensorTransform.position, xform.forward * current.HitValidationDistance, 
                        Color.red);

                    if (hit && hitInfo.distance < current.HitValidationDistance)
                    {
                        Debug.DrawRay(hitInfo.point, Vector3.up * 3.0f, Color.blue);
                    }
                }

                sensor.AddObservation(hit ? hitInfo.distance : current.RayDistance);
            }

            sensor.AddObservation(m_Acceleration);
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            base.OnActionReceived(actions);
            if(ContinuousActions) { InterpretContinuousActions(actions); }
            else { InterpretDiscreteActions(actions); }

            if (ShowRaycasts) Debug.DrawRay(AgentSensorTransform.position, m_Kart.Rigidbody.velocity, Color.blue);

            // find the next checkpoint when registering the current checkpoint that the agent has passed
            var next = (m_CheckpointIndex + 1) % Colliders.Length;
            var nextCollider = Colliders[next];

            // calculate offset between the agent's velocity and a vector pointing towards the next checkpoint
            var direction = (nextCollider.transform.position - m_Kart.transform.position).normalized;
            var kartVelocityToCheckpointDirectionOffset = Vector3.Dot(m_Kart.Rigidbody.velocity.normalized, direction);

            // Add rewards if the agent is heading in the right direction
            AddReward(kartVelocityToCheckpointDirectionOffset * TowardsCheckpointReward);
            AddReward((m_Acceleration - m_Brake > 0f ? 1f : 0f) * AccelerationReward);
            AddReward(m_Kart.LocalSpeed() * SpeedReward);
            AddReward(m_LastAccumulatedReward);
            m_LastAccumulatedReward = 0;
        }

        public override void OnEpisodeBegin()
        {
            switch (Mode)
            {
                case AgentMode.Training:
                    m_CheckpointIndex = Random.Range(0, Colliders.Length - 1);
                    var collider = Colliders[m_CheckpointIndex];
                    transform.localRotation = collider.transform.rotation;
                    transform.position = collider.transform.position;
                    m_Kart.Rigidbody.velocity = default;
                    m_Acceleration = 0f;
                    m_Brake = 0f;
                    m_Steering = 0f;
                    m_EndEpisode = false;
                    consecutive_hits = 0;
                    timeStampOfLastHit = 0f;
                    break;

                default:
                    break;
            }
        }

        void InterpretDiscreteActions(ActionBuffers actions)
        {   
          m_Steering = actions.DiscreteActions[0] - 1f;
          m_Acceleration = actions.DiscreteActions[1] >= 1f ? 1f : 0f ;
          m_Brake = actions.DiscreteActions[1] < 1f ? 1f : 0f;
        }

        void InterpretContinuousActions(ActionBuffers actions)
        {
          m_Steering = Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f);
          m_Acceleration = Mathf.Clamp(actions.ContinuousActions[1], 0f, 1f);
          m_Brake = Mathf.Clamp(actions.ContinuousActions[2], 0f, 1f);
        }

        public InputData GenerateInput()
        {
            return new InputData
            {
                Accelerate = m_Acceleration,
                Brake = m_Brake,
                TurnInput = m_Steering
            };
        }
    }

    public class GlobalPositionSideChannel : SideChannel
    {
        public GlobalPositionSideChannel()
        {
            // Use a specific GUID for this side channel
            ChannelId = new Guid("12345678-1234-1234-1234-123456789abc");
        }

        protected override void OnMessageReceived(IncomingMessage msg)
        {
            // Handle incoming messages if needed
        }

        public void SendGlobalPosition(Vector3 position)
        {
            using (var msgOut = new OutgoingMessage())
            {
                msgOut.WriteFloat32(position.x);
                msgOut.WriteFloat32(position.y);
                msgOut.WriteFloat32(position.z);
                QueueMessageToSend(msgOut);
            }
        }
    }

    public class CheckpointIndexSideChannel : SideChannel
    {
        public CheckpointIndexSideChannel()
        {
            // Use a specific GUID for this side channel
            ChannelId = new Guid("12345678-1234-1234-1234-123456789abd");
        }

        protected override void OnMessageReceived(IncomingMessage msg)
        {
            // Handle incoming messages if needed
        }

        public void SendCheckpointIndex(int index)
        {
            using (var msgOut = new OutgoingMessage())
            {
                msgOut.WriteFloat32(index);
                QueueMessageToSend(msgOut);
            }
        }
    }

    public class HitObjectSideChannel : SideChannel
    {
        public HitObjectSideChannel()
        {
            // Use a specific GUID for this side channel
            ChannelId = new Guid("12345678-1234-1234-1234-123456789abe");
        }

        protected override void OnMessageReceived(IncomingMessage msg)
        {
            // Handle incoming messages if needed
        }

        public void SendHitAction(int hit)
        {
            using (var msgOut = new OutgoingMessage())
            {
                msgOut.WriteFloat32(hit);
                QueueMessageToSend(msgOut);
            }
        }
    }

    
}
