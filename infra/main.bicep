// RBI RAG practice project on Azure
// Data layer: Storage (ADLS Gen2) + Document Intelligence + AI Search (Free) + Log Analytics + App Insights
// App layer:  Container Registry + managed identity + Container Apps environment + Container App
//
// Deploy in two phases (the app needs an image in the registry before it can be created):
//   1. without containerImage            -> registry, identity, environment, CI role assignments
//   2. CI pushes the image, then run again with containerImage=<registry>/rbi-rag-agent:<sha> and anthropicApiKey

targetScope = 'resourceGroup'

@description('Azure region for all resources')
param location string = resourceGroup().location

@description('Short prefix used in resource names')
param prefix string = 'rbirag'

@description('Full image reference for the Container App. Empty = do not create or change the app (phase 1).')
param containerImage string = ''

@secure()
@description('Anthropic API key (Claude Haiku answers), stored as a Container Apps secret. Needed only with containerImage.')
param anthropicApiKey string = ''

@description('Object ID of the GitHub Actions service principal (OIDC). Empty = no CI role assignments.')
param ciPrincipalId string = ''

@description('Azure AI Search index the app reads')
param searchIndexName string = 'rbi-compliance-chunks'

var suffix = uniqueString(resourceGroup().id)

// ---------- Storage: raw RBI circulars ----------
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: '${prefix}st${suffix}'
  location: location
  kind: 'StorageV2'
  sku: {
    name: 'Standard_LRS'
  }
  properties: {
    isHnsEnabled: true
    allowBlobPublicAccess: false
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource rawContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: 'raw-circulars'
}

// ---------- Document Intelligence (S0 tier, first 500 pages/month free) ----------
resource docIntel 'Microsoft.CognitiveServices/accounts@2024-10-01' = {
  name: '${prefix}-docint-${suffix}'
  location: location
  kind: 'FormRecognizer'
  sku: {
    name: 'S0'
  }
  properties: {
    customSubDomainName: '${prefix}-docint-${suffix}'
    publicNetworkAccess: 'Enabled'
  }
}

// ---------- AI Search (Free tier: 50 MB, no semantic ranker) ----------
resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: '${prefix}-search-${suffix}'
  location: location
  sku: {
    name: 'free'
  }
  properties: {
    replicaCount: 1
    partitionCount: 1
    hostingMode: 'default'
  }
}

// ---------- Observability ----------
resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${prefix}-law-${suffix}'
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: '${prefix}-appi-${suffix}'
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logs.id
  }
}

// ---------- Container Registry (Basic): stores the Docker images CI builds ----------
// No admin user: CI pushes with its OIDC identity (AcrPush), the app pulls with its managed identity (AcrPull).
resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: '${prefix}acr${suffix}'
  location: location
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: false
  }
}

// ---------- Managed identity: the app's own Azure identity (no password) ----------
resource appIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${prefix}-id-app-${suffix}'
  location: location
}

// Built-in role IDs (same in every Azure tenant)
var acrPullRole = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '7f951dda-4ed3-4680-a7ca-43fe172d538d')
var acrPushRole = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '8311e382-0749-4cb8-b61a-304f252e45ec')
var contributorRole = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'b24988ac-6180-42a0-ab88-20f7382dd24c')

// App identity may pull images from the registry
resource appAcrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, appIdentity.id, 'AcrPull')
  scope: acr
  properties: {
    roleDefinitionId: acrPullRole
    principalId: appIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// GitHub Actions (OIDC) may push images to the registry ...
resource ciAcrPush 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!empty(ciPrincipalId)) {
  name: guid(acr.id, ciPrincipalId, 'AcrPush')
  scope: acr
  properties: {
    roleDefinitionId: acrPushRole
    principalId: ciPrincipalId
    principalType: 'ServicePrincipal'
  }
}

// ... and update the Container App (Contributor on this resource group only, not the subscription)
resource ciContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!empty(ciPrincipalId)) {
  name: guid(resourceGroup().id, ciPrincipalId, 'Contributor')
  properties: {
    roleDefinitionId: contributorRole
    principalId: ciPrincipalId
    principalType: 'ServicePrincipal'
  }
}

// ---------- Container Apps environment: network + logging boundary for the app ----------
// Console logs go to the existing Log Analytics workspace.
resource containerEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${prefix}-cae-${suffix}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

// ---------- Container App: runs the Streamlit image (phase 2 only) ----------
resource app 'Microsoft.App/containerApps@2024-03-01' = if (!empty(containerImage)) {
  name: '${prefix}-app'
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${appIdentity.id}': {}
    }
  }
  properties: {
    managedEnvironmentId: containerEnv.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8501
        transport: 'auto'
      }
      registries: [
        {
          server: acr.properties.loginServer
          identity: appIdentity.id
        }
      ]
      secrets: [
        {
          name: 'anthropic-api-key'
          value: anthropicApiKey
        }
        {
          name: 'search-query-key'
          value: search.listQueryKeys().value[0].key   // read-only key: the app never writes to the index
        }
        {
          name: 'appinsights-connection'
          value: appInsights.properties.ConnectionString
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'rbi-rag-agent'
          image: containerImage
          resources: {
            cpu: json('1.0')
            memory: '2Gi'
          }
          env: [
            { name: 'VECTOR_BACKEND', value: 'azure_search' }
            { name: 'AZURE_SEARCH_ENDPOINT', value: 'https://${search.name}.search.windows.net' }
            { name: 'AZURE_SEARCH_INDEX', value: searchIndexName }
            { name: 'AZURE_SEARCH_KEY', secretRef: 'search-query-key' }
            { name: 'ANTHROPIC_API_KEY', secretRef: 'anthropic-api-key' }
            { name: 'PRIMARY_LLM_PROVIDER', value: 'anthropic' }
            { name: 'LLM_MODEL_NAME', value: 'claude-haiku-5-5' }
            { name: 'FALLBACK_LLM_PROVIDER', value: 'none' }
            { name: 'DAILY_QUESTION_LIMIT', value: '50' }
            { name: 'APPLICATIONINSIGHTS_CONNECTION_STRING', secretRef: 'appinsights-connection' }
          ]
        }
      ]
      scale: {
        minReplicas: 0   // scale to zero: no compute cost while idle
        maxReplicas: 1
      }
    }
  }
  dependsOn: [
    appAcrPull   // the identity must be allowed to pull before the first revision starts
  ]
}

output storageAccountName string = storage.name
output docIntelEndpoint string = docIntel.properties.endpoint
output searchEndpoint string = 'https://${search.name}.search.windows.net'
output appInsightsName string = appInsights.name
output acrName string = acr.name
output acrLoginServer string = acr.properties.loginServer
output containerAppName string = '${prefix}-app'
output appUrl string = empty(containerImage) ? '' : 'https://${app!.properties.configuration.ingress.fqdn}'