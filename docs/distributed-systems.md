# Distributed Systems Notes

## CAP Theorem
The CAP theorem states that a distributed system can only guarantee two of three properties simultaneously: Consistency, Availability, and Partition tolerance.
Consistency means every read receives the most recent write or an error.
Availability means every request receives a response, without guarantee it contains the most recent write.
Partition tolerance means the system continues to operate despite network partitions.

## Redis
Redis is an in-memory data structure store used as a database, cache, and message broker.
It supports data structures such as strings, hashes, lists, sets, and sorted sets.
Redis achieves high performance by storing data in memory rather than on disk.
Redis replication uses a master-replica model where replicas asynchronously sync from the master.
The PSYNC command is used during replication to synchronize state between master and replica.

## Consistent Hashing
Consistent hashing is a technique used in distributed systems to distribute data across nodes.
When a node is added or removed, only a fraction of keys need to be remapped.
Virtual nodes are used to ensure even distribution of data across physical nodes.
Systems like Amazon DynamoDB and Apache Cassandra use consistent hashing internally.

## Message Queues
A message queue is a form of asynchronous service-to-service communication.
Producers publish messages to a queue, and consumers process them independently.
Message queues decouple services, improve fault tolerance, and enable horizontal scaling.
Kafka uses a distributed log model where messages are persisted and consumers track their own offset.

## Consensus Algorithms
Consensus algorithms allow distributed nodes to agree on a single value despite failures.
The Raft algorithm divides consensus into leader election, log replication, and safety.
A leader is elected by majority vote and is responsible for replicating log entries to followers.
Paxos is another consensus algorithm known for being difficult to understand and implement.
Zookeeper uses a variant of Paxos called Zab for distributed coordination.
